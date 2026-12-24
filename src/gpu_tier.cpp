// SPDX-License-Identifier: MIT
// See gpu_tier.h. Mirrors tier_interleaved.inc stage by stage. Each GPU stage uses a kernel checked on its own by the
// tests in this folder (conv_fwd_test, bwd_conv_test, film_test, mixin_test, head_test, input_gain via gpu_tier_test,
// and batch_test for the batched path).
//
// Layout: the parameter arena is shared by all examples. The activation arena holds one copy per example at a fixed
// stride (as floats); every kernel reads and writes example b at b*as from its bound offset, with b = group y.
//
// Recording: a forward or backward pass is a list of groups of dispatches (and copies) that do not depend on each
// other, with one barrier after each group. Several tiers' lists can be recorded into one command buffer group by
// group (stepTogether, forwardTogether), so they share the barriers and fill the GPU together.
#include "gpu_tier.h"
#include "profile.h"

#include <algorithm>
#include <fstream>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

#include "vk_util.h"

namespace pnam::gpu {
namespace {

constexpr int HK = HEAD_KERNEL;
static_assert(HK == 16, "head_bwd_part.comp keeps HEAD_KERNEL (HKM) sums per thread: update it with HEAD_KERNEL");
constexpr size_t ALIGN = 256; // byte alignment of every sub-range (storage buffer offset alignment)
constexpr uint32_t WG_CHUNK = 128;   // samples per chunk of the mixin bias and input gain partials (their CH)
constexpr uint32_t WT_CHUNK = 2048;
constexpr uint32_t MX_CHUNK = 4096; // the fused mixin + FiLM backward's chunks (widths <= 8: it also sums the mixin weight gradient, and its
                                     // per-chunk tree reduction is worth amortizing over more samples)
constexpr int SKIP_EVERY = 8; // layers per skip_sum dispatch (each runs beside the next layer's forward; 2-8 measure alike)  // samples per chunk of the weight-gradient partials (conv_bwd_wgrad_tile; 512-1024 fastest)
using Push = std::array<uint32_t, 16>;

uint32_t FB(float f) {
	uint32_t u;
	std::memcpy(&u, &f, 4);
	return u;
}

std::atomic<bool> gHalfTraining{false};

int padOf(int i) { return (KERNEL[i] - 1) * DILATION[i]; }
int padMaxOf() {
	int m = 0;
	for (int i = 0; i < NL; i++) m = std::max(m, padOf(i));
	return m;
}

// ---- shared device, pipelines and the GPU lock (one device, one queue) ----
// the kernels specialized for the channel count (specialization constant 0) and the activation storage (constant 1:
// float32 or half, half.glsl), built once per (width, storage)
struct WidthPipes {
	vku::Pipe convFilm, convBwdDx, wgradTile, mixinFilmBwd, skipSum, gainGradPart, headFwd, headDskip, headPart, inputGain;
};
struct Shared {
	vku::Ctx ctx;
	std::mutex mu;
	vku::Pipe ctlScatter, chunkReduce, scanStats;
	vku::Pipe lossStft, lossGrad, lossScale, lossEnergy, lossDen; // the loss on the GPU (stepTogetherGpuLoss)
	std::mutex widthMu;
	std::map<uint32_t, WidthPipes> byWidth; // key: C * 2 + half // node-based: references stay valid as widths are added
};

#ifndef PNAM_GPU_SHADER_DIR
#define PNAM_GPU_SHADER_DIR "."
#endif
// $PNAM_GPU_SHADERS overrides the shader folder built into the binary
std::string shaderPath(const char* name) {
	const char* dir = std::getenv("PNAM_GPU_SHADERS");
	return std::string(dir ? dir : PNAM_GPU_SHADER_DIR) + "/" + name;
}

constexpr uint32_t PUSH_BYTES = sizeof(Push);

Shared& shared() {
	static Shared* s = [] {
		auto* sh = new Shared;
		vku::init(sh->ctx);
		auto& c = sh->ctx;
		sh->ctlScatter = vku::makePipe(c, shaderPath("ctl_scatter.spv").c_str(), 2, PUSH_BYTES);
		sh->chunkReduce = vku::makePipe(c, shaderPath("chunk_reduce.spv").c_str(), 2, PUSH_BYTES);
		sh->scanStats = vku::makePipe(c, shaderPath("scan_stats.spv").c_str(), 4, PUSH_BYTES);
		sh->lossStft = vku::makePipe(c, shaderPath("loss_stft.spv").c_str(), 3, PUSH_BYTES);
		sh->lossGrad = vku::makePipe(c, shaderPath("loss_grad.spv").c_str(), 3, PUSH_BYTES);
		sh->lossScale = vku::makePipe(c, shaderPath("loss_scale.spv").c_str(), 2, PUSH_BYTES);
		sh->lossEnergy = vku::makePipe(c, shaderPath("loss_energy.spv").c_str(), 2, PUSH_BYTES);
		sh->lossDen = vku::makePipe(c, shaderPath("loss_den.spv").c_str(), 1, PUSH_BYTES);
		return sh;
	}();
	return *s;
}

const WidthPipes& widthPipes(uint32_t C, bool half) {
	Shared& sh = shared();
	std::lock_guard<std::mutex> lk(sh.widthMu);
	const uint32_t key = C * 2 + (half ? 1 : 0);
	auto it = sh.byWidth.find(key);
	if (it == sh.byWidth.end()) {
		WidthPipes w;
		const uint32_t spec[2] = {C, half ? 1u : 0u}; // width, storage
		auto mk = [&](const char* spv, uint32_t nbind) {
			return vku::makePipe(sh.ctx, shaderPath(spv).c_str(), nbind, PUSH_BYTES, spec, 2);
		};
		{ // a copy compiled for this width, when there is one (see conv_film_fwd.comp), else the specialized one
			const std::string fixedName = "conv_film_fwd_c" + std::to_string(C) + ".spv";
			const bool fixedExists = std::ifstream(shaderPath(fixedName.c_str())).good();
			w.convFilm = mk(fixedExists ? fixedName.c_str() : "conv_film_fwd.spv", 12);
		}
		w.convBwdDx = mk("conv_bwd_dx.spv", 4);
		w.wgradTile = mk("conv_bwd_wgrad_tile.spv", 3);
		w.mixinFilmBwd = mk("mixin_film_bwd.spv", 10);
		w.skipSum = mk("skip_sum.spv", 3);
		w.gainGradPart = mk("input_gain_grad_part.spv", 3);
		w.headFwd = mk("head_fwd.spv", 4);
		w.headDskip = mk("head_bwd_dskip.spv", 3);
		w.headPart = mk("head_bwd_part.spv", 4);
		w.inputGain = mk("input_gain.spv", 3);
		it = sh.byWidth.emplace(key, w).first;
	}
	return it->second;
}

// ---- arenas: one device buffer per kind, sub-ranges by byte offset ----
struct Arena {
	vku::Buf buf{};
	size_t top = 0; // bytes planned so far
};
struct Ref {
	size_t off = 0; // bytes, of example 0 for the activation arena
	size_t n = 0;   // floats
};
Ref take(Arena& a, size_t floats) {
	Ref r;
	r.off = (a.top + ALIGN - 1) / ALIGN * ALIGN;
	r.n = floats;
	a.top = r.off + floats * sizeof(float);
	return r;
}
Ref sub(Ref r, size_t floatOff, size_t floats) { return {r.off + floatOff * sizeof(float), floats}; }

struct Bind {
	VkBuffer buf;
	VkDeviceSize off;
};
Bind bind(const Arena& a, Ref r) { return {a.buf.b, r.off}; }

// Records one command buffer, then submits and waits. Holds the GPU lock for its lifetime.
class Batch {
public:
	Batch() : c_(shared().ctx), lock_(shared().mu) {
		vkResetDescriptorPool(c_.dev, c_.dpool, 0);
		VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		cba.commandPool = c_.pool;
		cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cba.commandBufferCount = 1;
		VK(vkAllocateCommandBuffers(c_.dev, &cba, &cb_));
		VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		VK(vkBeginCommandBuffer(cb_, &bi));
	}
	// fills are not ordered against each other: call sync() after a group of them
	void fill(const Arena& a, size_t byteOff, size_t bytes) { vkCmdFillBuffer(cb_, a.buf.b, byteOff, bytes, 0); }
	void fillBuf(VkBuffer buf, size_t byteOff, size_t bytes) { vkCmdFillBuffer(cb_, buf, byteOff, bytes, 0); }
	// copies are not ordered against the commands around them either: end their group with sync()
	void copyAsync(VkBuffer src, VkBuffer dst, const std::vector<VkBufferCopy>& rc) {
		if (rc.empty()) return;
		vkCmdCopyBuffer(cb_, src, dst, static_cast<uint32_t>(rc.size()), rc.data());
	}
	void sync() { barrier(); }
	// dispatch without a barrier, so it can overlap with the commands around it: use only for a group of dispatches
	// that neither read what another one in the group writes nor write the same memory, and end the group with sync()
	void dispatchAsync(const vku::Pipe& p, const std::vector<Bind>& binds, const Push& push, uint32_t gx, uint32_t gy) {
		record(p, binds, push, gx, gy);
	}
	// ends, submits and waits; afterwards the results can be read
	void run() {
		VK(vkEndCommandBuffer(cb_));
		VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VkFence fence;
		VK(vkCreateFence(c_.dev, &fi, nullptr, &fence));
		VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		si.commandBufferCount = 1;
		si.pCommandBuffers = &cb_;
		VK(vkQueueSubmit(c_.queue, 1, &si, fence));
		VK(vkWaitForFences(c_.dev, 1, &fence, VK_TRUE, UINT64_MAX));
		vkDestroyFence(c_.dev, fence, nullptr);
		vkFreeCommandBuffers(c_.dev, c_.pool, 1, &cb_);
	}

private:
	void record(const vku::Pipe& p, const std::vector<Bind>& binds, const Push& push, uint32_t gx, uint32_t gy) {
		VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
		dsa.descriptorPool = c_.dpool;
		dsa.descriptorSetCount = 1;
		dsa.pSetLayouts = &p.dsl;
		VkDescriptorSet ds;
		VK(vkAllocateDescriptorSets(c_.dev, &dsa, &ds));
		std::vector<VkDescriptorBufferInfo> infos(binds.size());
		std::vector<VkWriteDescriptorSet> writes(binds.size());
		for (size_t i = 0; i < binds.size(); i++) {
			infos[i] = {binds[i].buf, binds[i].off, VK_WHOLE_SIZE};
			writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
			writes[i].dstSet = ds;
			writes[i].dstBinding = static_cast<uint32_t>(i);
			writes[i].descriptorCount = 1;
			writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			writes[i].pBufferInfo = &infos[i];
		}
		vkUpdateDescriptorSets(c_.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
		vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
		vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
		vkCmdPushConstants(cb_, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push.data());
		vkCmdDispatch(cb_, gx, gy, 1);
	}
	void barrier() {
		VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
		mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
		mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
		                   VK_ACCESS_TRANSFER_WRITE_BIT;
		const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
		vkCmdPipelineBarrier(cb_, st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
	}
	vku::Ctx& c_;
	std::lock_guard<std::mutex> lock_;
	VkCommandBuffer cb_{};
};

// A pass is a list of groups; each group's commands are independent, and a barrier follows each group.
using Group = std::function<void(Batch&)>;
using Groups = std::vector<Group>;
// Records the lists group by group: group s of every list, then one barrier, then group s + 1.
void recordGroups(Batch& b, const std::vector<const Groups*>& lists) {
	size_t n = 0;
	for (const Groups* g : lists) n = std::max(n, g->size());
	for (size_t s = 0; s < n; s++) {
		for (const Groups* g : lists)
			if (s < g->size()) (*g)[s](b);
		b.sync();
	}
}

// ---- host-side control math: the same formulas as tier_interleaved.inc and model.cpp ----
float sigmoidF(float x) { return 1.f / (1.f + std::exp(-x)); }
float siluF(float x) { return x * sigmoidF(x); }

class GpuTier final : public Tier {
public:
	// inference: a forward-only arena (the layers share their activation buffers: see build()), for scan()
	GpuTier(const Layout& lo, size_t len, size_t cap, bool inference = false)
	    : lo_(lo), T_(static_cast<uint32_t>(len)), cap_(static_cast<uint32_t>(cap)), c_(lo.C), P_(lo.P), H_(lo.H),
	      D_(lo.D), padMax_(padMaxOf()), inference_(inference) {
		if (c_ < 1) throw std::runtime_error("gpu tier: no channels");
		if (cap_ < 1) throw std::runtime_error("gpu tier: capacity must be at least 1");
		setMode(false);
		plan();
	}

	// A scan's tier is built and dropped once per tier of the model: give its device memory back, or the next tier's batch is sized
	// against a heap this one still holds. (Training tiers live as long as the process and are not released.)
	~GpuTier() override {
		if (!inference_) return;
		auto& c = shared().ctx;
		for (vku::Buf* b : {&pa_.buf, &aa_.buf, &wsA_.buf, &wsM_.buf, &wsB_.buf, &fp_.buf, &paStage_, &ioAudio_, &ioCtl_, &ioDy_, &ioOut_,
		                    &lossFg_, &lossOut_, &ioLossOut_, &scanIn_})
			if (b->b != VK_NULL_HANDLE) vku::destroy(c, *b);
	}

	size_t length() const override { return T_; }

	void forward(const float* w, const float* audio, const float* knobs, float* y) override {
		runBatch(1, w, audio, knobs, nullptr, nullptr, y);
	}

	double step(const float* w, const float* audio, const float* knobs, const LossFn& lossFn, float* grad,
	            float* y) override {
		double loss = 0;
		BatchLossFn fn = [&](const float* yy, float* dd) { loss = lossFn(yy, dd); };
		runBatch(1, w, audio, knobs, &fn, grad, y);
		return loss;
	}

	void forwardBatch(long B, const float* w, const float* audio, const float* knobs, long P, float* y) override {
		if (P != P_) throw std::runtime_error("gpu tier: knob count mismatch");
		runBatch(B, w, audio, knobs, nullptr, nullptr, y);
	}

	void stepBatch(long B, const float* w, const float* audio, const float* knobs, long P, const BatchLossFn& loss,
	               float* grad) override {
		if (P != P_) throw std::runtime_error("gpu tier: knob count mismatch");
		runBatch(B, w, audio, knobs, &loss, grad, nullptr);
	}

	// The pieces of runBatch, for running several tiers in one submission (stepTogether, forwardTogether):
	// begin (host: weights, control, inputs into the staging buffers), forwardGroups recorded and run, endForward
	// (outputs into y()); then for a step, the loss into dy(), beginBackward, backwardGroups recorded and run,
	// endBackward (gradient).
	void begin(long B, const float* w, const float* audio, const float* knobs, long P, bool training = false) {
		if (P != P_) throw std::runtime_error("gpu tier: knob count mismatch");
		setMode(training && halfTraining() && !forceFp32_ && c_ % 2 == 0);
		if (B < 1 || B > cap_) throw std::runtime_error("gpu tier: batch size outside the tier capacity");
		n_ = static_cast<uint32_t>(B);
		const size_t T = T_, C = c_;
		load(w);
		for (uint32_t e = 0; e < n_; e++) control(w, knobs + e * P_, ctl_[e]);
		std::memcpy(ioAudioMap_, audio, n_ * T * sizeof(float));
		for (uint32_t e = 0; e < n_; e++)
			for (int l = 0; l < NL; l++) {
				float* dst = reinterpret_cast<float*>(ioCtlMap_) + (static_cast<size_t>(e) * NL + l) * 2 * C;
				std::memcpy(dst, ctl_[e].gm[l].data(), C * sizeof(float));
				std::memcpy(dst + C, ctl_[e].bt[l].data(), C * sizeof(float));
			}
		std::memcpy(paStageMap_, paHost_.data(), paBytes_);
	}
	Groups forwardGroups() { return forwardGroupsImpl(); }
	// debugging (PNAM_DBG_DUMP=path): example 0's activation arena after the forward pass, and an index of its arrays
	void debugDump(const char* path) {
		auto& c = shared().ctx;
		const size_t bytes = aaBytesOne_;
		vku::Buf host = vku::makeBufReadback(c, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		Batch b;
		b.copyAsync(aa_.buf.b, host.b, {{0, 0, bytes}});
		b.sync();
		b.run();
		void* m = nullptr;
		VK(vkMapMemory(c.dev, host.m, 0, VK_WHOLE_SIZE, 0, &m));
		vku::invalidate(c, host, 0);
		if (FILE* f = std::fopen(path, "wb")) {
			std::fwrite(m, 1, bytes, f);
			std::fclose(f);
		}
		if (FILE* f = std::fopen((std::string(path) + ".idx").c_str(), "w")) {
			auto line = [&](const std::string& n, Ref r) { std::fprintf(f, "%s %zu %zu\n", n.c_str(), r.off / 4, r.n); };
			for (int l = 0; l < NL; l++) {
				line("L" + std::to_string(l) + ".gm", L_[l].gm);
				line("L" + std::to_string(l) + ".bt", L_[l].bt);
				line("L" + std::to_string(l) + ".x", L_[l].x);
				line("L" + std::to_string(l) + ".hpre", L_[l].hpre);
				line("L" + std::to_string(l) + ".a", L_[l].a);
			}
			line("inp", inp_);
			line("sk", sk_);
			line("yRaw", yRaw_);
			line("yOut", yOut_d_);
			std::fclose(f);
		}
		vkUnmapMemory(c.dev, host.m);
	}
	void endForward() {
		vku::invalidate(shared().ctx, ioOut_, 0);
		if (const char* dp = std::getenv("PNAM_DBG_DUMP")) debugDump(dp);
		std::memcpy(yOut_.data(), ioOutMap_, static_cast<size_t>(n_) * T_ * sizeof(float));
	}
	const float* y() const { return yOut_.data(); }
	float* dy() { return dy_.data(); }
	// uploads dy; with half storage scaled by a power of two that puts its largest value in [1, 2) (the gradients are
	// far below half precision's smallest normal number otherwise), undone when the gradient is read back
	void beginBackward() {
		const size_t cnt = static_cast<size_t>(n_) * T_;
		invS_ = 1.f;
		if (half_) {
			// the largest magnitude, by the bits of |dy| (integers order like the floats; NaN and infinity compare above
			// every finite value), with independent accumulators so that the loop runs wide
			const uint32_t* u = reinterpret_cast<const uint32_t*>(dy_.data());
			uint32_t mu[8] = {0, 0, 0, 0, 0, 0, 0, 0};
			size_t i8 = 0;
			for (; i8 + 8 <= cnt; i8 += 8)
				for (int k = 0; k < 8; k++) mu[k] = std::max(mu[k], u[i8 + k] & 0x7FFFFFFFu);
			for (; i8 < cnt; i8++) mu[0] = std::max(mu[0], u[i8] & 0x7FFFFFFFu);
			uint32_t mbits = 0;
			for (int k = 0; k < 8; k++) mbits = std::max(mbits, mu[k]);
			float m;
			std::memcpy(&m, &mbits, sizeof m);
			if (m > 0 && std::isfinite(m)) {
				const float S = std::ldexp(1.f, -std::ilogb(m));
				invS_ = 1.f / S;
				float* dst = reinterpret_cast<float*>(ioDyMap_);
				for (size_t i = 0; i < cnt; i++) dst[i] = dy_[i] * S;
				return;
			}
		}
		std::memcpy(ioDyMap_, dy_.data(), cnt * sizeof(float));
	}
	bool half() const { return half_; }
	// after the backward pass: false if a gradient overflowed half precision (then redo the step with forceFp32)
	bool gradientFinite() {
		vku::invalidate(shared().ctx, ioOut_, 0);
		vku::invalidate(shared().ctx, paStage_, 0);
		const float* pa = reinterpret_cast<const float*>(paStageMap_);
		for (int l = 0; l < NL; l++)
			for (Ref r : {L_[l].gwf, L_[l].gl1, L_[l].gl1b})
				for (size_t k = 0; k < r.n; k++)
					if (!std::isfinite(pa[r.off / 4 + k])) return false;
		const float* o = reinterpret_cast<const float*>(ioOutMap_);
		for (size_t k = 0, n = static_cast<size_t>(n_) * NL * 4 * c_; k < n; k++)
			if (!std::isfinite(o[k])) return false;
		return true;
	}
	void forceFp32(bool f) { forceFp32_ = f; }

	// ---- the loss on the GPU (after begin): the target goes up with the step; forward, loss and backward are then
	// one submission (stepGroupsWithLoss), and lossResult() reads the loss and the loss scale back ----
	size_t arenaBytesOne() const { return aaBytesOne_; }
	void beginLoss(const gpu::LossSpec& s, const float* target, long lead, long T) {
		if (n_ > 64) throw std::runtime_error("gpu tier: the GPU loss handles at most 64 examples");
		if (static_cast<uint32_t>(lead + T) != T_) throw std::runtime_error("gpu tier: history + samples != the tier length");
		lossMode_ = true;
		ls_ = s;
		lossLead_ = static_cast<uint32_t>(lead);
		lossT_ = static_cast<uint32_t>(T);
		std::memcpy(ioDyMap_, target, static_cast<size_t>(n_) * T * sizeof(float)); // ioDy_ is free: no dy is uploaded
	}
	// forward, the loss, and the readbacks of both (validation: no backward pass)
	Groups forwardLossGroups() {
		keepOut_ = true;
		Groups g = forwardGroupsImpl();
		keepOut_ = false;
		Groups l = lossGroups();
		g.insert(g.end(), l.begin(), l.end());
		g.push_back([=, this](Batch& b) {
			b.copyAsync(lossOut_.b, ioLossOut_.b, {{0, 0, lossLayout(lossT_).words * sizeof(float)}});
		});
		return g;
	}
	Groups stepGroupsWithLoss() {
		Groups g = forwardGroupsImpl();
		Groups l = lossGroups();
		Groups b = backwardGroupsImpl();
		g.insert(g.end(), l.begin(), l.end());
		g.insert(g.end(), b.begin(), b.end());
		return g;
	}
	// this tier's loss (the examples' sum, as Engine::step adds them); also sets the gradient's unscaling
	double lossResult() {
		vku::invalidate(shared().ctx, ioLossOut_, 0);
		const LossLayout L = lossLayout(lossT_);
		const float* o = reinterpret_cast<const float*>(ioLossOutMap_);
		invS_ = half_ ? 1.f / o[1] : 1.f;
		const double B = ls_.batchTotal > 0 ? static_cast<double>(ls_.batchTotal) : static_cast<double>(n_), T = lossT_;
		double total = 0;
		for (uint32_t e = 0; e < n_; e++) {
			double num = 0;
			for (uint32_t w = 0; w < L.gx; w++) num += o[L.esrOff + e * L.gx + w];
			total += ls_.mse ? num / (B * T) : num / o[L.denOff + e] / B;
		}
		if (ls_.mrstftWeight != 0.f) {
			size_t off = L.stftOff;
			for (int r = 0; r < 3; r++) {
				const double H = (512u << r) / 2, wgt = static_cast<double>(ls_.mrstftWeight) / (3.0 * B * (H + 1) * L.F[r]);
				double sum = 0;
				for (size_t k = 0, nk = static_cast<size_t>(n_) * L.F[r]; k < nk; k++) sum += o[off + k]; // (e, frame) rows
				total += sum * wgt;
				off += static_cast<size_t>(cap_) * L.F[r];
			}
		}
		return total;
	}
	void endLoss() { lossMode_ = false; }
	Groups backwardGroups() { return backwardGroupsImpl(); }
	void endBackward(float* grad) {
		vku::invalidate(shared().ctx, ioOut_, 0);
		vku::invalidate(shared().ctx, paStage_, 0);
		finishGradient(n_, grad);
	}

	// ---- the gate scan (inference tiers): see scan() below ----
	// Every example of a scan is one block of the clip (T_ = history + block samples of input, the block's outputs after the
	// history), rendered with the corner's knobs. The input blocks are uploaded once (scanIn_) and copied on the device.
	// Per example the device reduces the output to (max |y|, sum y^2) per granule of G samples, after the product's DC
	// blocker, so only 2 floats per granule come back.
	void scanAll(const float* w, const float* clip, long n, const std::vector<std::vector<float>>& knobs, long L, long G,
	             bool dc, double a, std::vector<float>& segMax, std::vector<float>& segSumsq) {
		if (!inference_) throw std::logic_error("gpu tier: scan needs an inference tier");
		const long hist = T_ - L, blocks = (n + L - 1) / L, S = L / G, nSeg = blocks * S;
		const long corners = static_cast<long>(knobs.size());
		auto& c = shared().ctx;
		// the input blocks, once
		{
			std::vector<float> in(static_cast<size_t>(blocks) * T_, 0.f);
			for (long b = 0; b < blocks; b++) {
				const long from = b * L - hist, off = from < 0 ? 0 : from;
				for (long t = 0; t < static_cast<long>(T_); t++) {
					const long sm = off + t;
					in[static_cast<size_t>(b) * T_ + t] = sm < n ? clip[sm] : 0.f;
				}
			}
			const size_t bytes = in.size() * sizeof(float);
			scanIn_ = vku::makeBufUsage(c, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
			vku::Buf st = vku::makeBufUsage(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
			void* m = nullptr;
			VK(vkMapMemory(c.dev, st.m, 0, VK_WHOLE_SIZE, 0, &m));
			std::memcpy(m, in.data(), bytes);
			vkUnmapMemory(c.dev, st.m);
			Batch b;
			b.copyAsync(st.b, scanIn_.b, {{0, 0, bytes}});
			b.sync();
			b.run();
			vku::destroy(c, st);
		}
		const VkBufferUsageFlags sUse = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		vku::Buf st = vku::makeBufReadback(c, static_cast<size_t>(cap_) * 2 * sizeof(float), sUse);
		vku::Buf meta = vku::makeBufUsage(c, static_cast<size_t>(cap_) * 4 * sizeof(float), sUse | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false); // host writes
		vku::Buf seg = vku::makeBufReadback(c, static_cast<size_t>(cap_) * S * 2 * sizeof(float), sUse);
		void* mp = nullptr;
		VK(vkMapMemory(c.dev, st.m, 0, VK_WHOLE_SIZE, 0, &mp));
		float* stM = static_cast<float*>(mp);
		VK(vkMapMemory(c.dev, meta.m, 0, VK_WHOLE_SIZE, 0, &mp));
		float* metaM = static_cast<float*>(mp);
		VK(vkMapMemory(c.dev, seg.m, 0, VK_WHOLE_SIZE, 0, &mp));
		float* segM = static_cast<float*>(mp);

		setMode(false);
		load(w);
		std::memcpy(paStageMap_, paHost_.data(), paBytes_);
		segMax.assign(static_cast<size_t>(corners) * nSeg, 0.f);
		segSumsq.assign(segMax.size(), 0.f);
		const long total = corners * blocks;
		const double aPow = std::pow(a, static_cast<double>(L - 1));
		double xRun = 0, yRun = 0; // the blocker's true state before the next slot's block (reset at each corner's first block)
		long ctlCorner = -1;
		for (long e0 = 0; e0 < total; e0 += cap_) {
			const long m = std::min<long>(cap_, total - e0);
			n_ = static_cast<uint32_t>(m);
			scanBlockOf_.resize(m);
			for (long k = 0; k < m; k++) {
				const long corner = (e0 + k) / blocks, blk = (e0 + k) % blocks;
				if (corner != ctlCorner) {
					control(w, knobs[corner].data(), ctl_[0]);
					ctlCorner = corner;
				}
				scanBlockOf_[k] = static_cast<uint32_t>(blk);
				float* dst0 = reinterpret_cast<float*>(ioCtlMap_) + static_cast<size_t>(k) * NL * 2 * c_;
				for (int l = 0; l < NL; l++) {
					float* dst = dst0 + static_cast<size_t>(l) * 2 * c_;
					std::memcpy(dst, ctl_[0].gm[l].data(), c_ * sizeof(float));
					std::memcpy(dst + c_, ctl_[0].bt[l].data(), c_ * sizeof(float));
				}
				metaM[k * 4] = blk == 0 ? 0.f : static_cast<float>(hist); // block 0 starts at the clip's sample 0
				metaM[k * 4 + 1] = metaM[k * 4 + 2] = 0.f;
			}
			Groups g = forwardGroups();
			auto stats = [=, this, &st, &meta, &seg](uint32_t mode) {
				return [=, this, &st, &meta, &seg](Batch& b) {
					b.dispatchAsync(shared().scanStats, {{aa_.buf.b, 0}, {st.b, 0}, {meta.b, 0}, {seg.b, 0}},
					                {n_, as_, static_cast<uint32_t>(yOut_d_.off / 4), static_cast<uint32_t>(L), static_cast<uint32_t>(G), mode,
					                 dc ? 1u : 0u, FB(static_cast<float>(a))},
					                (n_ + 63) / 64, 1);
				};
			};
			g.push_back(stats(dc ? 0u : 1u));
			{
				Batch b;
				recordGroups(b, {&g});
				b.run();
			}
			if (dc) {
				vku::invalidate(c, st, 0);
				for (long k = 0; k < m; k++) {
					const long blk = (e0 + k) % blocks;
					if (blk == 0) xRun = yRun = 0;
					metaM[k * 4 + 1] = static_cast<float>(xRun);
					metaM[k * 4 + 2] = static_cast<float>(yRun);
					const double yEnd = stM[k * 2] + aPow * (-xRun + a * yRun);
					yRun = yEnd;
					xRun = stM[k * 2 + 1];
				}
				Groups g2;
				g2.push_back(stats(1u));
				Batch b;
				recordGroups(b, {&g2});
				b.run();
			}
			vku::invalidate(c, seg, 0);
			for (long k = 0; k < m; k++) {
				const long corner = (e0 + k) / blocks, blk = (e0 + k) % blocks;
				for (long q = 0; q < S; q++) {
					segMax[static_cast<size_t>(corner) * nSeg + blk * S + q] = segM[(k * S + q) * 2];
					segSumsq[static_cast<size_t>(corner) * nSeg + blk * S + q] = segM[(k * S + q) * 2 + 1];
				}
			}
		}
		vkUnmapMemory(c.dev, st.m);
		vkUnmapMemory(c.dev, seg.m);
		vkUnmapMemory(c.dev, meta.m);
		vku::destroy(c, st);
		vku::destroy(c, meta);
		vku::destroy(c, seg);
	}
	size_t scanArenaBytes() const { return aaBytesOne_; }

private:
	struct LayerRefs {
		Ref wf, wt, gwf, l1f, l1t, gl1, bias, mix, l1b, gl1b; // parameter arena (shared by examples)
		Ref gm, bt;                                           // activation arena: per example FiLM gain and bias
		Ref x, hpre, a;                                       // activation arena
	};
	// per-example host state of the control path
	struct Ctl {
		std::vector<float> cond, hidden;
		std::vector<float> gm[NL], bt[NL];
	};

	Layout lo_;
	uint32_t T_, cap_;
	int c_, P_, H_, D_;
	int padMax_;
	bool inference_ = false;
	uint32_t as_ = 0; // per-example stride of the activation arena, floats
	uint32_t n_ = 0;  // examples in the current batch (begin)
	const WidthPipes* wp_ = nullptr; // the kernels specialized for c_ and the current storage
	bool half_ = false;              // the activation arrays are half in this pass (half.glsl)
	bool forceFp32_ = false;
	int arenaMode_ = 0;              // storage the activation arena was last used with: its zero pads depend on it
	float invS_ = 1.f;               // 1 / the loss scale of the backward pass in progress
	size_t eb_ = 4;                  // bytes per element of the half-capable arrays
	size_t paBytes_ = 0, aaBytesOne_ = 0;

	// device-local. Chunk partial sums, one buffer per gradient that can be in flight at the same time:
	// wsA_ the dilated convolution's weights, wsM_ the mixin's weights, wsB_ the fused mixin + FiLM backward's sums
	// (5C per chunk) and the input gain. fp_: each example's FiLM sums, [B][NL][4C] (gain, bias, mixin, conv bias),
	// read back after the backward pass.
	Arena pa_, aa_, wsA_, wsM_, wsB_, fp_;
	vku::Buf paStage_, ioAudio_, ioCtl_, ioDy_, ioOut_; // host-visible staging and I/O
	char *paStageMap_ = nullptr, *ioAudioMap_ = nullptr, *ioCtlMap_ = nullptr, *ioDyMap_ = nullptr, *ioOutMap_ = nullptr;
	std::vector<float> paHost_; // host image of the parameter arena (weights)
	LayerRefs L_[NL];
	Ref hw_, ghw_, ghbias_, gscale_, rech_, grech_;                             // parameter arena
	Ref inp_, sk_, dskip_, yRaw_, yOut_d_, dyd_, dh_, dxs_;  // activation arena
	Ref tgt_;                                                // the loss target (GPU loss)
	// the loss on the GPU: frame gradients of the STFT terms, the sums and the loss scale (device), their readback
	vku::Buf lossFg_, lossOut_, ioLossOut_;
	char* ioLossOutMap_ = nullptr;
	bool keepOut_ = false;  // with lossMode_: the output is read back too (validation)
	bool lossMode_ = false; // this step has its loss on the GPU: no dy upload, no output readback
	gpu::LossSpec ls_{};
	uint32_t lossLead_ = 0, lossT_ = 0;

	// host copies
	std::vector<float> hostW_, yOut_, dy_, outH_;
	std::vector<Ctl> ctl_;
	vku::Buf scanIn_;                 // inference tiers: the clip's input blocks, T floats each
	std::vector<uint32_t> scanBlockOf_; // the block each example of the batch renders
	float hbias_ = 0, headScale_ = 1;

	// Plans both arenas. The same sequence of take() calls is made twice: once to measure, once after allocation.
	template <class F> void build(F&& alloc) {
		const size_t c = c_, T = T_;
		// Inference: no backward pass reads the layers' activations, so the layers share them. x_i alternates between two
		// buffers (layer i reads one and writes the other), hpre and a are rewritten by every layer, and the skip sum is
		// added after each layer (forwardGroupsInference). That is 5 arrays of T x C where training keeps 3 per layer.
		Ref xs[2], hp, ap;
		if (inference_) {
			xs[0] = alloc(aa_, (padMax_ + T) * c);
			xs[1] = alloc(aa_, (padMax_ + T) * c);
			hp = alloc(aa_, T * c);
			ap = alloc(aa_, c <= 8 ? 1 : T * c);
		}
		for (int i = 0; i < NL; i++) {
			LayerRefs& L = L_[i];
			const size_t K = KERNEL[i];
			L.wf = alloc(pa_, K * c * c);
			L.wt = alloc(pa_, K * c * c);
			L.gwf = alloc(pa_, K * c * c);
			L.l1f = alloc(pa_, c * c);
			L.l1t = alloc(pa_, c * c);
			L.gl1 = alloc(pa_, c * c);
			L.bias = alloc(pa_, c);
			L.mix = alloc(pa_, c);
			L.l1b = alloc(pa_, c);
			L.gl1b = alloc(pa_, c);
			L.gm = alloc(aa_, c);
			L.bt = alloc(aa_, c);
			if (inference_) {
				L.x = xs[i & 1];
				L.hpre = hp;
				L.a = ap;
				continue;
			}
			L.x = alloc(aa_, (padMax_ + T) * c);
			L.hpre = alloc(aa_, T * c);
			L.a = alloc(aa_, c <= 8 ? 1 : T * c); // (up to width 8 a is not stored: skip_sum.comp recomputes it from hpre)
		}
		hw_ = alloc(pa_, HK * c);
		ghw_ = alloc(pa_, HK * c);
		ghbias_ = alloc(pa_, 1);
		gscale_ = alloc(pa_, 1);
		rech_ = alloc(pa_, c);
		grech_ = alloc(pa_, c);
		inp_ = alloc(aa_, T);
		sk_ = alloc(aa_, (HK - 1 + T) * c);
		if (!inference_) dskip_ = alloc(aa_, (HK - 1 + T) * c);
		yRaw_ = alloc(aa_, T);
		yOut_d_ = alloc(aa_, T);
		if (inference_) return; // (no backward pass, no loss)
		dyd_ = alloc(aa_, T);
		dh_ = alloc(aa_, (T + padMax_) * c);
		dxs_ = alloc(aa_, T * c);
		tgt_ = alloc(aa_, T);
	}

	void setMode(bool half) {
		half_ = half;
		eb_ = half ? 2 : 4;
		wp_ = &widthPipes(static_cast<uint32_t>(c_), half);
	}
	// byte offset of a sub-range of a half-capable array, floatOff elements in
	Ref esub(Ref r, size_t elemOff, size_t n) const { return {r.off + elemOff * eb_, n}; }
	// A view of an array of the arena from sub-range r: bound at the device's storage buffer offset alignment at or
	// below r (a sub-range's offset is a multiple of its element size only), with the rest, in elements, for the shader
	// to add to its indices (always even in half mode: the offsets are whole rows of an even channel count).
	struct View {
		Bind bind;
		uint32_t shift;
	};
	View view(const Arena& a, Ref r) const {
		const size_t al = shared().ctx.storageAlign, o = r.off - r.off % al;
		return {{a.buf.b, o}, static_cast<uint32_t>((r.off - o) / eb_)};
	}

	void plan() {
		build([](Arena& a, size_t n) {
			a.top = (a.top + ALIGN - 1) / ALIGN * ALIGN;
			Ref r{a.top, n};
			a.top += n * sizeof(float);
			return r;
		});
		auto& c = shared().ctx;
		const VkBufferUsageFlags devUse = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		const VkBufferUsageFlags hostUse = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		const size_t paBytes = pa_.top, aaOne = aa_.top;
		pa_.top = aa_.top = 0;
		build([](Arena& a, size_t n) { return take(a, n); });
		if (pa_.top != paBytes || aa_.top != aaOne) throw std::logic_error("gpu tier: arena plan mismatch");
		for (int i = 1; i < NL; i++) // skip_sum.comp and ctl_scatter.comp step through the layers at one stride
			if (L_[i].a.off - L_[i - 1].a.off != L_[1].a.off - L_[0].a.off ||
			    L_[i].hpre.off - L_[i - 1].hpre.off != L_[1].a.off - L_[0].a.off ||
			    L_[i].gm.off - L_[i - 1].gm.off != L_[1].gm.off - L_[0].gm.off ||
			    L_[i].bt.off - L_[i - 1].bt.off != L_[1].gm.off - L_[0].gm.off)
				throw std::logic_error("gpu tier: the layers' arrays are not at a fixed stride");
		paBytes_ = paBytes;
		aaBytesOne_ = (aaOne + ALIGN - 1) / ALIGN * ALIGN;
		as_ = static_cast<uint32_t>(aaBytesOne_ / sizeof(float));
		pa_.buf = vku::makeBufUsage(c, paBytes_, devUse, true);
		aa_.buf = vku::makeBufUsage(c, aaBytesOne_ * cap_, devUse, true);
		int maxK = 0;
		for (int i = 0; i < NL; i++) maxK = std::max(maxK, KERNEL[i]);
		const size_t chunksMax = inference_ ? 1 : cap_ * ((T_ + WG_CHUNK - 1) / WG_CHUNK),
		             wChunksMax = inference_ ? 1 : cap_ * ((T_ + WT_CHUNK - 1) / WT_CHUNK);
		// wsA_ also holds the head's chunk sums (HK*C + 2 per chunk) before the last layer's backward
		wsA_.buf = vku::makeBufUsage(c, wChunksMax * std::max<size_t>(maxK * c_ * c_, HK * c_ + 2) * sizeof(float), devUse, true);
		wsM_.buf = vku::makeBufUsage(c, wChunksMax * c_ * c_ * sizeof(float), devUse, true);
		wsB_.buf = vku::makeBufUsage(c, chunksMax * 5 * c_ * sizeof(float), devUse, true);
		fp_.buf = vku::makeBufUsage(c, static_cast<size_t>(inference_ ? 1 : cap_) * NL * 4 * c_ * sizeof(float), devUse, true);
		paHost_.assign(paBytes_ / sizeof(float), 0.f);
		paStage_ = vku::makeBufUsage(c, paBytes_, hostUse, false);
		const size_t T = T_, C = c_;
		const size_t ioEx = inference_ ? 1 : cap_; // (inference: the input comes from the scan's device buffer, no dy)
		ioAudio_ = vku::makeBufUsage(c, ioEx * T * sizeof(float), hostUse, false);
		ioDy_ = vku::makeBufUsage(c, ioEx * T * sizeof(float), hostUse, false);
		ioCtl_ = vku::makeBufUsage(c, cap_ * NL * 2 * C * sizeof(float), hostUse | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
		ioOut_ = vku::makeBufReadback(c, (inference_ ? 1 : outFloats()) * sizeof(float), hostUse);
		if (!inference_) {
			const LossLayout ll = lossLayout(T_);
			lossFg_ = vku::makeBufUsage(c, ll.fgFloats * sizeof(float), devUse, true);
			lossOut_ = vku::makeBufUsage(c, ll.words * sizeof(float), devUse, true);
			ioLossOut_ = vku::makeBufReadback(c, ll.words * sizeof(float), hostUse);
			void* lm = nullptr;
			VK(vkMapMemory(c.dev, ioLossOut_.m, 0, VK_WHOLE_SIZE, 0, &lm));
			ioLossOutMap_ = static_cast<char*>(lm);
		}
		void* m = nullptr;
		VK(vkMapMemory(c.dev, paStage_.m, 0, paBytes_, 0, &m)); paStageMap_ = static_cast<char*>(m);
		VK(vkMapMemory(c.dev, ioAudio_.m, 0, VK_WHOLE_SIZE, 0, &m)); ioAudioMap_ = static_cast<char*>(m);
		VK(vkMapMemory(c.dev, ioDy_.m, 0, VK_WHOLE_SIZE, 0, &m)); ioDyMap_ = static_cast<char*>(m);
		VK(vkMapMemory(c.dev, ioCtl_.m, 0, VK_WHOLE_SIZE, 0, &m)); ioCtlMap_ = static_cast<char*>(m);
		VK(vkMapMemory(c.dev, ioOut_.m, 0, VK_WHOLE_SIZE, 0, &m)); ioOutMap_ = static_cast<char*>(m);
		yOut_.assign(inference_ ? 0 : cap_ * T, 0.f);
		dy_.assign(inference_ ? 0 : cap_ * T, 0.f);
		ctl_.resize(cap_);
		// Zero the activation arena once. The regions read before any kernel writes them stay zero from here on, as
		// nothing writes them: every layer's front pad (history) of x, the skip accumulator's front pad (the head's
		// history) and the tail of dh (the backward convolution's taps past the end).
		Batch b;
		b.fill(aa_, 0, aaBytesOne_ * cap_);
		b.sync();
		b.run();
	}

	void paRead(Ref r, float* dst, size_t n) {
		const float* src = reinterpret_cast<const float*>(paStageMap_) + r.off / 4;
		for (size_t k = 0; k < n; k++) dst[k] = src[k] * invS_; // the gradients (invS_: the loss scale of half storage)
	}
	void paWrite(Ref r, const float* src, size_t n) { std::memcpy(paHost_.data() + r.off / 4, src, n * sizeof(float)); }
	// Byte offsets into the host-visible readback buffer: the outputs after the forward pass, the FiLM sums after
	// the backward pass (a copy of fp_, same layout).
	size_t outPart(uint32_t e, int l, int kind) const {
		return ((static_cast<size_t>(e) * NL + l) * 4 * c_ + static_cast<size_t>(kind) * c_) * sizeof(float);
	}
	size_t outFloats() const { return static_cast<size_t>(cap_) * std::max<size_t>(T_, static_cast<size_t>(NL) * 4 * c_); }
	size_t aaOff(Ref r, uint32_t e) const { return r.off + static_cast<size_t>(e) * aaBytesOne_; }

	// Weights in kernel layout (tier_interleaved.inc load()), uploaded to the parameter arena.
	void load(const float* w) {
		hostW_.assign(w, w + lo_.total);
		const int c = c_;
		for (int l = 0; l < NL; l++) {
			const LayerRefs& L = L_[l];
			const auto& o = lo_.l[l];
			const int K = KERNEL[l];
			std::vector<float> wf(K * c * c), wt(K * c * c), l1f(c * c), l1t(c * c);
			for (int i = 0; i < c; i++)
				for (int j = 0; j < c; j++) {
					for (int k = 0; k < K; k++) {
						const float v = w[o.conv + static_cast<size_t>(i * c + j) * K + k];
						wf[(k * c + j) * c + i] = v;
						wt[((K - 1 - k) * c + i) * c + j] = v;
					}
					l1f[j * c + i] = l1t[i * c + j] = w[o.l1 + i * c + j];
				}
			std::vector<float> mix(c), bias(c), l1b(c);
			for (int i = 0; i < c; i++) {
				mix[i] = w[o.mix + i];
				bias[i] = w[o.convb + i];
				l1b[i] = w[o.l1b + i];
			}
			paWrite(L.wf, wf.data(), wf.size());
			paWrite(L.wt, wt.data(), wt.size());
			paWrite(L.l1f, l1f.data(), l1f.size());
			paWrite(L.l1t, l1t.data(), l1t.size());
			paWrite(L.mix, mix.data(), mix.size());
			paWrite(L.bias, bias.data(), bias.size());
			paWrite(L.l1b, l1b.data(), l1b.size());
		}
		std::vector<float> hw(HK * c), rech(c);
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < c; j++) hw[k * c + j] = w[lo_.head + j * HK + k];
		for (int j = 0; j < c; j++) rech[j] = w[lo_.rech + j];
		paWrite(hw_, hw.data(), hw.size());
		paWrite(rech_, rech.data(), rech.size());
		hbias_ = w[lo_.head + HK * c];
		headScale_ = w[lo_.total - 1];
	}

	// Knob encoder and FiLM gamma/beta per layer for one example, as control() in tier_interleaved.inc.
	void control(const float* w, const float* knobs, Ctl& k) {
		const int P = P_, H = H_, c = c_, D = D_;
		k.cond.assign(D, 0.f);
		k.hidden.assign(H, 0.f);
		std::copy(knobs, knobs + P, k.cond.begin());
		for (int r = 0; r < H; r++) {
			float v = w[lo_.enc1b + r];
			for (int p = 0; p < P; p++) v += w[lo_.enc1 + static_cast<size_t>(r) * P + p] * knobs[p];
			k.hidden[r] = v;
		}
		for (int r = 0; r < H; r++) {
			float v = w[lo_.enc2b + r];
			for (int q = 0; q < H; q++) v += w[lo_.enc2 + static_cast<size_t>(r) * H + q] * siluF(k.hidden[q]);
			k.cond[P + r] = std::tanh(v);
		}
		for (int l = 0; l < NL; l++) {
			k.gm[l].assign(c, 0.f);
			k.bt[l].assign(c, 0.f);
			for (int r = 0; r < 2 * c; r++) {
				float v = w[lo_.l[l].filmb + r];
				for (int p = 0; p < D; p++) v += w[lo_.l[l].film + static_cast<size_t>(r) * D + p] * k.cond[p];
				if (r < c) k.gm[l][r] = v;
				else k.bt[l][r - c] = v;
			}
		}
	}

	// Runs B examples. loss == nullptr: forward only. grad != nullptr: backward, accumulated over the batch.
	void runBatch(long B, const float* w, const float* audio, const float* knobs, const BatchLossFn* loss,
	              float* grad, float* y) {
		begin(B, w, audio, knobs, P_, grad != nullptr);
		{
			const Groups g = forwardGroups();
			Batch b;
			recordGroups(b, {&g});
			b.run();
		}
		endForward();
		if (loss) (*loss)(yOut_.data(), dy_.data());
		if (grad) {
			beginBackward();
			const Groups g = backwardGroups();
			Batch b;
			recordGroups(b, {&g});
			b.run();
			if (half_ && !gradientFinite()) { // a half-precision overflow: redo the pass in float32
				forceFp32_ = true;
				runBatch(B, w, audio, knobs, loss, grad, y);
				forceFp32_ = false;
				return;
			}
			endBackward(grad);
		}
		if (y) std::memcpy(y, yOut_.data(), static_cast<size_t>(n_) * T_ * sizeof(float));
	}

	// workgroups along x of conv_film_fwd and conv_bwd_dx: one invocation per sample (all channels), 64
	// per workgroup
	uint32_t convGroups() const { return (T_ + 63) / 64; }
	// chunk counts over the batch: the 128-sample chunks of the input gain partials, and the 1024-sample chunks of the
	// weight-gradient partials and of the fused mixin + FiLM backward
	uint32_t chunksPerEx() const { return (T_ + WG_CHUNK - 1) / WG_CHUNK; }
	uint32_t nChunks(uint32_t n) const { return n * chunksPerEx(); }
	uint32_t wChunksPerEx() const { return (T_ + WT_CHUNK - 1) / WT_CHUNK; }
	uint32_t nWChunks(uint32_t n) const { return n * wChunksPerEx(); }
	// chunks of the fused mixin + FiLM backward (wsB_, wsM_): larger than the convolution's for the widths that fuse the
	// mixin weight gradient; the wider ones run wgrad_tile on wsM_ and share its chunks
	uint32_t mxChunk() const { return c_ <= 8 ? MX_CHUNK : WT_CHUNK; }
	uint32_t mxChunksPerEx() const { return (T_ + mxChunk() - 1) / mxChunk(); }
	uint32_t nMxChunks(uint32_t n) const { return n * mxChunksPerEx(); }
	// g[k][j][i] += sum over the batch of d[t][i] * x[t + k*dil][j], in two steps: wgradPart writes the chunk partial
	// sums into ws, then reduce() adds the chunks into g.
	void wgradPart(Batch& b, Bind d, Bind x, uint32_t xShift, const Arena& ws, uint32_t dil, uint32_t K, uint32_t n) {
		const uint32_t T = T_, c = c_, chunksPerEx = (T + WT_CHUNK - 1) / WT_CHUNK;
		// tap blocks of at most 3 taps, output-channel blocks of 8, input channels in pairs; combos = pairs * blocks
		const uint32_t KBn = (K + 2) / 3, KB = (K + KBn - 1) / KBn, combos = ((c + 1) / 2) * ((c + 7) / 8) * KBn;
		const uint32_t NCw = std::min<uint32_t>(combos, 64);
		b.dispatchAsync(wp_->wgradTile, {d, x, {ws.buf.b, 0}}, {T, dil, K, c, as_, chunksPerEx, KB, NCw, xShift}, nWChunks(n),
		                (combos + NCw - 1) / NCw);
	}
	// g += the sum over all chunks of values [off, off + W) of each chunk row (stride floats per row)
	void reduce(Batch& b, const Arena& ws, Ref g, uint32_t W, uint32_t chunks, uint32_t stride, uint32_t off = 0) {
		b.dispatchAsync(shared().chunkReduce, {{ws.buf.b, 0}, bind(pa_, g)}, {chunks, stride, off, 0, 1, 0}, W, 1);
	}

	// Layout of lossOut_ in 32-bit words: [0] largest |dy| bits, [1] the loss scale, then per example the ESR gradient
	// factor, the ESR denominator, the target-energy sums, the squared-error sums, and the STFT frame sums
	// (resolutions in sequence, each [cap][F]). Also the frame-gradient buffer's size.
	struct LossLayout {
		uint32_t gx, g2Off, denOff, enOff, esrOff, stftOff, F[3];
		size_t words, fgFloats;
	};
	LossLayout lossLayout(uint32_t T) const {
		LossLayout L{};
		const uint32_t cap = cap_;
		L.gx = (T + 255) / 256;
		L.g2Off = 8;
		L.denOff = L.g2Off + cap;
		L.enOff = L.denOff + cap;
		L.esrOff = L.enOff + cap * L.gx;
		L.stftOff = L.esrOff + cap * L.gx;
		size_t nF = 0;
		for (int r = 0; r < 3; r++) {
			L.F[r] = 1 + T / (128u << r);
			nF += static_cast<size_t>(cap) * L.F[r];
			L.fgFloats += static_cast<size_t>(cap) * L.F[r] * (512u << r);
		}
		L.words = L.stftOff + nF;
		return L;
	}
	// target up; the sums zeroed | the STFT frames (FFT, magnitudes, frame gradients) and the target energies |
	// the ESR denominators | dy: the ESR term and the frames' gradients added up | (half) dy scaled
	Groups lossGroups() {
		const uint32_t T = lossT_, lead = lossLead_, as = as_, n = n_, cap = cap_;
		const LossLayout L = lossLayout(T);
		const gpu::LossSpec s = ls_;
		const double Btot = s.batchTotal > 0 ? static_cast<double>(s.batchTotal) : static_cast<double>(n);
		const bool half = half_, stft = s.mrstftWeight != 0.f, pre = s.preEmph > 0.f;
		const uint32_t yOff = static_cast<uint32_t>(yOut_d_.off / 4) + lead, tOff = static_cast<uint32_t>(tgt_.off / 4) + lead,
		               dyOff = static_cast<uint32_t>(dyd_.off / 4) + lead;
		Groups g;
		g.push_back([=, this](Batch& b) {
			std::vector<VkBufferCopy> rc;
			for (uint32_t e = 0; e < n; e++) rc.push_back({e * T * sizeof(float), aaOff(tgt_, e) + lead * sizeof(float), T * sizeof(float)});
			b.copyAsync(ioDy_.b, aa_.buf.b, rc);
			b.fillBuf(lossOut_.b, 0, 8 * sizeof(float));
		});
		g.push_back([=, this](Batch& b) {
			if (stft) {
				size_t pOff = L.stftOff;
				for (uint32_t r = 0; r < 3; r++) {
					const double H = (512u << r) / 2;
					const float wgt = static_cast<float>(static_cast<double>(s.mrstftWeight) / (3.0 * Btot * (H + 1) * L.F[r]));
					b.dispatchAsync(shared().lossStft, {{aa_.buf.b, 0}, {lossFg_.b, 0}, {lossOut_.b, 0}},
					                {r, T, as, yOff, tOff, cap, static_cast<uint32_t>(pOff), FB(wgt)}, L.F[r], n);
					pOff += static_cast<size_t>(cap) * L.F[r];
				}
			}
			b.dispatchAsync(shared().lossEnergy, {{aa_.buf.b, 0}, {lossOut_.b, 0}},
			                {T, as, tOff, pre ? 1u : 0u, FB(s.preEmph), L.enOff}, L.gx, n);
		});
		g.push_back([=, this](Batch& b) {
			b.dispatchAsync(shared().lossDen, {{lossOut_.b, 0}}, {n, T, L.gx, L.enOff, L.denOff, L.g2Off, s.mse ? 1u : 0u, FB(s.floor),
			                 FB(s.batchTotal > 0 ? static_cast<float>(s.batchTotal) : 0.f),
			                 FB(s.meanEnergy > 0 ? static_cast<float>(s.meanEnergy) : 0.f)}, 1, 1);
		});
		g.push_back([=, this](Batch& b) {
			const uint32_t flags = (s.mse ? 1u : 0u) | (pre ? 2u : 0u) | (stft ? 4u : 0u) | (half ? 8u : 0u);
			b.dispatchAsync(shared().lossGrad, {{aa_.buf.b, 0}, {lossFg_.b, 0}, {lossOut_.b, 0}},
			                {T, as, yOff, tOff, dyOff, cap, flags, FB(pre ? s.preEmph : 0.f), L.esrOff, L.g2Off}, L.gx, n);
		});
		if (half)
			g.push_back([=, this](Batch& b) {
				b.dispatchAsync(shared().lossScale, {{aa_.buf.b, 0}, {lossOut_.b, 0}}, {T, as, dyOff}, L.gx, n);
			});
		return g;
	}

	// Groups: transfers; x0 = rech * input; per layer conv + FiLM + mixin (one kernel); the skip sum; the head; the output
	// copy.
	Groups forwardGroupsImpl() {
		const uint32_t T = T_, c = c_, as = as_, n = n_;
		Groups g;
		if (arenaMode_ != (half_ ? 1 : 0)) {
			// the zero pads (the history in front of every layer's input, the skip accumulator's, the tail of dh) are
			// at other bytes in the other storage: zero the arena again
			arenaMode_ = half_ ? 1 : 0;
			g.push_back([=, this](Batch& b) { b.fill(aa_, 0, aaBytesOne_ * cap_); });
		}
		g.push_back([=, this](Batch& b) {
			b.copyAsync(paStage_.b, pa_.buf.b, {{0, 0, paBytes_}});
			// (the front pads read before they are written stay zero from plan(); every other activation is fully
			// written by its kernel)
			std::vector<VkBufferCopy> rc;
			if (inference_) { // the scan's blocks are on the device already (scanIn_): one copy per example, no upload
				for (uint32_t e = 0; e < n; e++)
					rc.push_back({static_cast<size_t>(scanBlockOf_[e]) * T * sizeof(float), aaOff(inp_, e), T * sizeof(float)});
				b.copyAsync(scanIn_.b, aa_.buf.b, rc);
				return;
			}
			for (uint32_t e = 0; e < n; e++) rc.push_back({e * T * sizeof(float), aaOff(inp_, e), T * sizeof(float)});
			b.copyAsync(ioAudio_.b, aa_.buf.b, rc);
		});
		// x0 = rech * input, stored after the front pad; and the per-example FiLM gains and biases, from the upload
		// buffer into the arena
		g.push_back([=, this](Batch& b) {
			const uint32_t ls = static_cast<uint32_t>((L_[1].gm.off - L_[0].gm.off) / sizeof(float));
			b.dispatchAsync(shared().ctlScatter, {{ioCtl_.b, 0}, {aa_.buf.b, 0}},
			                {n * NL * 2 * c, c, static_cast<uint32_t>(NL), as,
			                 static_cast<uint32_t>(L_[0].gm.off / sizeof(float)),
			                 static_cast<uint32_t>(L_[0].bt.off / sizeof(float)), ls},
			                (n * NL * 2 * c + 63) / 64, 1);
			const View x0 = view(aa_, esub(L_[0].x, padMax_ * c, T * c));
			b.dispatchAsync(wp_->inputGain, {bind(aa_, inp_), bind(pa_, rech_), x0.bind},
			                {T, c, as, x0.shift}, ((T * c + 1) / 2 + 63) / 64, n); // one invocation per pair of elements
		});
		// sk (+)= a_l0 + ... + a_{l1-1}
		auto skipSum = [=, this](Batch& b, int l0, int l1) {
			const uint32_t ls = static_cast<uint32_t>((L_[1].a.off - L_[0].a.off) / sizeof(float));
			const View sv = view(aa_, esub(sk_, (HK - 1) * c, T * c));
			const uint32_t lsg = static_cast<uint32_t>((L_[1].gm.off - L_[0].gm.off) / sizeof(float));
			b.dispatchAsync(wp_->skipSum, {bind(aa_, c <= 8 ? L_[l0].hpre : L_[l0].a), sv.bind, {aa_.buf.b, 0}},
			                {T * c, as, ls, static_cast<uint32_t>(l1 - l0), l0 > 0 ? 1u : 0u, sv.shift,
			                 static_cast<uint32_t>(L_[l0].gm.off / sizeof(float)), static_cast<uint32_t>(L_[l0].bt.off / sizeof(float)), lsg},
			                ((T * c + 1) / 2 + 255) / 256, n);
		};
		for (int i = 0; i < NL; i++) {
			// conv + FiLM + mixin in one kernel: h = conv + mix*in, a = leaky(h*gm + bt), sk += a, and (not in the last
			// layer) x_{i+1} = x_i + conv1x1(a) + bias. The conv reads x from (padMax - pad) so that tap k of sample t
			// is storage row t + k*dil; the last tap is x_i at t.
			g.push_back([=, this](Batch& b) {
				const LayerRefs& L = L_[i];
				const uint32_t K = KERNEL[i], dil = DILATION[i], pad = padOf(i);
				const bool mixin = i < NL - 1;
				const View xv = view(aa_, esub(L.x, (padMax_ - pad) * c, (pad + T) * c));
				// the last layer writes no x_{i+1}: bind its own input there (not written)
				const View xn = view(aa_, esub(mixin ? L_[i + 1].x : L.x, padMax_ * c, T * c));
				b.dispatchAsync(wp_->convFilm,
				                {xv.bind, bind(pa_, L.wf), bind(pa_, L.bias), bind(aa_, L.hpre), bind(aa_, inp_),
				                 bind(aa_, L.gm), bind(aa_, L.bt), bind(pa_, L.mix), bind(aa_, L.a),
				                 bind(pa_, L.l1f), bind(pa_, L.l1b), xn.bind},
				                {T, dil, K, c, as, mixin ? 1u : 0u, xv.shift, xn.shift}, convGroups(), n);
				// the skip sum of the previous SKIP_EVERY layers (done; this layer does not touch sk or their a)
				if (!inference_ && i > 0 && i % SKIP_EVERY == 0) skipSum(b, i - SKIP_EVERY, i);
			});
			// inference: every layer overwrites hpre and a, so its skip sum is added before the next layer starts
			if (inference_) g.push_back([=, this](Batch& b) { skipSum(b, i, i + 1); });
		}
		if (!inference_) g.push_back([=, this](Batch& b) { skipSum(b, (NL - 1) / SKIP_EVERY * SKIP_EVERY, NL); });
		g.push_back([=, this](Batch& b) {
			b.dispatchAsync(wp_->headFwd, {bind(aa_, sk_), bind(pa_, hw_), bind(aa_, yRaw_), bind(aa_, yOut_d_)},
			                {T, c, HK, FB(hbias_), FB(headScale_), as}, (T + 63) / 64, n);
		});
		if (inference_) return g; // the scan reduces the output on the device (scan_stats.comp)
		g.push_back([=, this](Batch& b) {
			std::vector<VkBufferCopy> rc;
			for (uint32_t e = 0; e < n; e++) rc.push_back({aaOff(yOut_d_, e), e * T * sizeof(float), T * sizeof(float)});
			b.copyAsync(aa_.buf.b, ioOut_.b, rc);
		});
		if (lossMode_ && !keepOut_) g.pop_back(); // the loss reads the output on the device
		return g;
	}

	// Groups, from the output back:
	//   transfers (dy in; zero the running input gradient dx). The gradient accumulators are zero already: the
	//   forward's upload of the parameter arena wrote paHost_'s zeros there; the tail of dh stays zero from plan();
	//   the head (gradient into the skip accumulator, and the chunk sums of the head's weight, bias and scale
	//   gradients in wsA_, reduced in the last layer's group A);
	//   per layer, two groups:
	//     A. the previous layer's convolution weight reduce; the fused mixin + FiLM backward (reads dx, writes dh and
	//        the chunk sums in wsB_); the mixin weight partials (read dx and the saved activation);
	//     B. the reduces of A's sums (mixin bias and weights; each example's FiLM sums into fp_); the convolution
	//        weight partials (read dh) and dx += conv^T(dh) (dx is no longer read by A);
	//   the first layer's weight reduce and the input gain partials; their reduce; the readback copies.
	Groups backwardGroupsImpl() {
		const uint32_t T = T_, c = c_, as = as_, n = n_, cpe = chunksPerEx(), wcpe = wChunksPerEx(), mcpe = mxChunksPerEx();
		Groups g;
		g.push_back([=, this](Batch& b) {
			if (!lossMode_) { // (with the loss on the device, dy is already there)
				std::vector<VkBufferCopy> rc;
				for (uint32_t e = 0; e < n; e++) rc.push_back({e * T * sizeof(float), aaOff(dyd_, e), T * sizeof(float)});
				b.copyAsync(ioDy_.b, aa_.buf.b, rc);
			}
			for (uint32_t e = 0; e < n; e++) b.fill(aa_, aaOff(dxs_, e), dxs_.n * sizeof(float));
		});
		g.push_back([=, this](Batch& b) {
			b.dispatchAsync(wp_->headDskip, {bind(aa_, dyd_), bind(pa_, hw_), bind(aa_, dskip_)},
			                {T, c, HK, FB(hbias_), FB(headScale_), as}, (((T + HK - 1) * c + 1) / 2 + 63) / 64, n);
			b.dispatchAsync(wp_->headPart, {bind(aa_, sk_), bind(aa_, dyd_), bind(aa_, yRaw_), {wsA_.buf.b, 0}},
			                {T, c, HK, FB(hbias_), FB(headScale_), as, wcpe}, nWChunks(n), 1);
		});
		for (int i = NL - 1; i >= 0; i--) {
			const bool mixin = i < NL - 1;
			g.push_back([=, this](Batch& b) { // A
				const LayerRefs& L = L_[i];
				if (mixin) {
					reduce(b, wsA_, L_[i + 1].gwf, KERNEL[i + 1] * c * c, nWChunks(n), KERNEL[i + 1] * c * c);
				} else { // the last layer, first in the backward pass: the head's chunk sums
					const uint32_t W = HK * c + 2;
					reduce(b, wsA_, ghw_, HK * c, nWChunks(n), W, 0);
					reduce(b, wsA_, ghbias_, 1, nWChunks(n), W, HK * c);
					reduce(b, wsA_, gscale_, 1, nWChunks(n), W, HK * c + 1);
				}
				const View dsRows = view(aa_, esub(dskip_, (HK - 1) * c, T * c));
				b.dispatchAsync(wp_->mixinFilmBwd,
				                {bind(aa_, dxs_), bind(pa_, L.l1t), dsRows.bind, bind(aa_, L.bt), bind(aa_, L.hpre),
				                 bind(aa_, inp_), bind(aa_, L.gm), bind(aa_, dh_), {wsB_.buf.b, 0}, {wsM_.buf.b, 0}},
				                {T, c, as, mcpe, mixin ? 1u : 0u, dsRows.shift}, nMxChunks(n), 1);
				// (c <= 8: the pass above also wrote the mixin weight gradient's chunk sums into wsM_)
				if (mixin && c > 8) wgradPart(b, bind(aa_, dxs_), bind(aa_, L.a), 0, wsM_, 0, 1, n);
			});
			g.push_back([=, this](Batch& b) { // B
				const LayerRefs& L = L_[i];
				if (mixin) {
					reduce(b, wsB_, L.gl1b, c, nMxChunks(n), 5 * c);
					reduce(b, wsM_, L.gl1, c * c, nMxChunks(n), c * c);
				}
				// each example's FiLM sums (values [C, 5C) of its chunk rows) into fp_[e][i]
				b.dispatchAsync(shared().chunkReduce, {{wsB_.buf.b, 0}, {fp_.buf.b, 0}},
				                {mcpe, 5 * c, c, NL * 4 * c, 0, static_cast<uint32_t>(i) * 4 * c}, 4 * c, n);
				const uint32_t K = KERNEL[i], dil = DILATION[i], pad = padOf(i);
				const View xv = view(aa_, esub(L.x, (padMax_ - pad) * c, (pad + T) * c));
				wgradPart(b, bind(aa_, dh_), xv.bind, xv.shift, wsA_, dil, K, n);
				b.dispatchAsync(wp_->convBwdDx, {bind(aa_, dh_), bind(pa_, L.wt), bind(aa_, dxs_), bind(aa_, dxs_)},
				                {T, dil, K, c, as}, convGroups(), n);
			});
		}
		// the first layer's weight reduce, and the input gain: grad rech[j] = sum over the batch of dx0[t][j] * in[t]
		g.push_back([=, this](Batch& b) {
			reduce(b, wsA_, L_[0].gwf, KERNEL[0] * c * c, nWChunks(n), KERNEL[0] * c * c);
			b.dispatchAsync(wp_->gainGradPart, {bind(aa_, dxs_), bind(aa_, inp_), {wsB_.buf.b, 0}}, {T, c, as, cpe},
			                nChunks(n), 1);
		});
		g.push_back([=, this](Batch& b) { reduce(b, wsB_, grech_, c, nChunks(n), c); });
		g.push_back([=, this](Batch& b) {
			b.copyAsync(fp_.buf.b, ioOut_.b, {{0, 0, static_cast<size_t>(n) * NL * 4 * c * sizeof(float)}});
			b.copyAsync(pa_.buf.b, paStage_.b, {{0, 0, paBytes_}});
			if (lossMode_) b.copyAsync(lossOut_.b, ioLossOut_.b, {{0, 0, lossLayout(lossT_).words * sizeof(float)}});
		});
		return g;
	}

	// Reads the accumulators and maps them into the export layout, as addGrad() in tier_interleaved.inc.
	void finishGradient(uint32_t n, float* out) {
		const int c = c_, D = D_, H = H_;
		std::vector<float> ghw(HK * c), ghb(1), gsc(1);
		paRead(ghw_, ghw.data(), ghw.size());
		paRead(ghbias_, ghb.data(), 1);
		paRead(gscale_, gsc.data(), 1);
		out[lo_.total - 1] += gsc[0];
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < c; j++) out[lo_.head + j * HK + k] += ghw[k * c + j];
		out[lo_.head + HK * c] += ghb[0];
		// copy the readback once, then read the copy
		const size_t partFloats = static_cast<size_t>(n) * NL * 4 * c;
		outH_.resize(partFloats);
		std::memcpy(outH_.data(), ioOutMap_, partFloats * sizeof(float));
		if (invS_ != 1.f)
			for (float& v : outH_) v *= invS_;
		const float* outF = outH_.data();
		std::vector<float> grech(c);
		paRead(grech_, grech.data(), c);
		for (int j = 0; j < c; j++) out[lo_.rech + j] += grech[j];
		for (int l = 0; l < NL; l++) {
			const LayerRefs& L = L_[l];
			const auto& o = lo_.l[l];
			const int K = KERNEL[l];
			std::vector<float> gwf(K * c * c), gl1(c * c), gl1b(c);
			paRead(L.gwf, gwf.data(), gwf.size());
			paRead(L.gl1, gl1.data(), gl1.size());
			paRead(L.gl1b, gl1b.data(), c);
			for (int i = 0; i < c; i++)
				for (int j = 0; j < c; j++) {
					for (int k = 0; k < K; k++)
						out[o.conv + static_cast<size_t>(i * c + j) * K + k] += gwf[(k * c + j) * c + i];
					out[o.l1 + i * c + j] += gl1[j * c + i];
				}
			for (int i = 0; i < c; i++) out[o.l1b + i] += gl1b[i];
		}
		for (uint32_t e = 0; e < n; e++) {
			const Ctl& k = ctl_[e];
			std::vector<float> dcond(D, 0.f);
			for (int l = 0; l < NL; l++) {
				const float* dg = outF + outPart(e, l, 0) / sizeof(float);
				const float* db = outF + outPart(e, l, 1) / sizeof(float);
				const float* gmix = outF + outPart(e, l, 2) / sizeof(float);
				const float* gbias = outF + outPart(e, l, 3) / sizeof(float);
				const auto& o = lo_.l[l];
				for (int i = 0; i < c; i++) {
					out[o.mix + i] += gmix[i];
					out[o.convb + i] += gbias[i];
				}
				for (int r = 0; r < 2 * c; r++) {
					const float d = r < c ? dg[r] : db[r - c];
					out[o.filmb + r] += d;
					const size_t row = o.film + static_cast<size_t>(r) * D;
					for (int p = 0; p < D; p++) out[row + p] += d * k.cond[p];
					if (H)
						for (int p = 0; p < D; p++) dcond[p] += d * hostW_[row + p];
				}
			}
			if (H) encoderGrad(out, dcond, k);
		}
	}

	// knob encoder backward for one example, as encoderGrad() in tier_interleaved.inc
	void encoderGrad(float* out, const std::vector<float>& dcond, const Ctl& k) {
		const int P = P_, H = H_;
		std::vector<float> d2(H), d1(H, 0.f);
		for (int r = 0; r < H; r++) d2[r] = dcond[P + r] * (1.f - k.cond[P + r] * k.cond[P + r]);
		for (int r = 0; r < H; r++) {
			out[lo_.enc2b + r] += d2[r];
			for (int q = 0; q < H; q++) {
				out[lo_.enc2 + static_cast<size_t>(r) * H + q] += d2[r] * siluF(k.hidden[q]);
				d1[q] += d2[r] * hostW_[lo_.enc2 + static_cast<size_t>(r) * H + q];
			}
		}
		for (int q = 0; q < H; q++) {
			const float s = sigmoidF(k.hidden[q]);
			const float d = d1[q] * s * (1.f + k.hidden[q] * (1.f - s));
			out[lo_.enc1b + q] += d;
			for (int p = 0; p < P; p++) out[lo_.enc1 + static_cast<size_t>(q) * P + p] += d * k.cond[p];
		}
	}
};

} // namespace

void setHalfTraining(bool on) { gHalfTraining = on; }
bool halfTraining() { return gHalfTraining; }

bool available() {
	try {
		shared();
		return true;
	} catch (...) {
		return false;
	}
}

std::unique_ptr<Tier> makeGpuTier(const Layout& lo, size_t T, size_t capacity) {
	if (!available()) throw std::runtime_error("no Vulkan compute device (set PNAM_GPU_SHADERS to the shader folder)");
	return std::make_unique<GpuTier>(lo, T, capacity);
}

void scan(const Layout& lo, const float* w, const float* clip, long n, const std::vector<std::vector<float>>& knobs, long block,
          long granule, bool dcBlock, double a, long batch, std::vector<float>& segMax, std::vector<float>& segSumsq) {
	if (!available()) throw std::runtime_error("no Vulkan compute device (set PNAM_GPU_SHADERS to the shader folder)");
	if (block % granule != 0) throw std::invalid_argument("gpu scan: the block is not a whole number of granules");
	const size_t T = static_cast<size_t>(historyLength()) + block;
	// examples per submission: as many as the arena (one device buffer) holds, at most 512, or the requested number
	size_t one;
	{
		GpuTier probe(lo, T, 1, true);
		one = probe.scanArenaBytes();
	}
	// (the arena is one device buffer: at most the device's buffer limit, 2 GiB, and 60% of the device memory still free)
	const size_t room = std::min<size_t>({static_cast<size_t>(shared().ctx.maxBuf), size_t{2} << 30,
	                                      static_cast<size_t>(vku::freeDeviceBytes(shared().ctx) / 10 * 6)});
	const size_t limit = std::max<size_t>(1, room / one);
	size_t cap = batch > 0 ? static_cast<size_t>(batch) : std::min<size_t>(512, limit);
	cap = std::max<size_t>(1, std::min(cap, limit));
	GpuTier tier(lo, T, cap, true);
	tier.scanAll(w, clip, n, knobs, block, granule, dcBlock, a, segMax, segSumsq);
}

long maxExamples(const Layout& lo, size_t T) {
	const std::unique_ptr<Tier> t = makeGpuTier(lo, T, 1);
	const size_t one = dynamic_cast<GpuTier&>(*t).arenaBytesOne();
	return static_cast<long>(std::max<size_t>(1, shared().ctx.maxBuf / one));
}

namespace {
GpuTier& gpuTierOf(Tier* t) {
	auto* g = dynamic_cast<GpuTier*>(t);
	if (!g) throw std::logic_error("gpu: a tier passed to stepTogether/forwardTogether is not a GPU tier");
	return *g;
}
// one submission for every tier's groups, recorded group by group so the tiers share the barriers
void runTogether(const std::vector<GpuTier*>& ts, Groups (GpuTier::*make)()) {
	std::vector<Groups> gs;
	gs.reserve(ts.size());
	for (GpuTier* t : ts) gs.push_back((t->*make)());
	std::vector<const Groups*> lists;
	for (const Groups& g : gs) lists.push_back(&g);
	Batch b;
	recordGroups(b, lists);
	b.run();
}
} // namespace

void stepTogether(const std::vector<StepJob>& jobs, long B, const float* audio, const float* knobs, long P,
                  const MultiLossFn& loss) {
	std::vector<GpuTier*> ts;
	for (const StepJob& j : jobs) {
		ts.push_back(&gpuTierOf(j.tier));
		ts.back()->begin(B, j.w, audio, knobs, P, true);
	}
	runTogether(ts, &GpuTier::forwardGroups);
	std::vector<const float*> y;
	std::vector<float*> dy;
	for (GpuTier* t : ts) {
		t->endForward();
		y.push_back(t->y());
		dy.push_back(t->dy());
	}
	loss(y, dy);
	for (GpuTier* t : ts) t->beginBackward();
	runTogether(ts, &GpuTier::backwardGroups);
	bool finite = true;
	for (GpuTier* t : ts) finite = (!t->half() || t->gradientFinite()) && finite;
	if (!finite) { // a half-precision overflow: redo the step in float32 (the gradients are not yet accumulated)
		for (GpuTier* t : ts) t->forceFp32(true);
		stepTogether(jobs, B, audio, knobs, P, loss);
		for (GpuTier* t : ts) t->forceFp32(false);
		return;
	}
	for (size_t k = 0; k < ts.size(); k++) ts[k]->endBackward(jobs[k].grad);
}

double stepTogetherGpuLoss(const std::vector<StepJob>& jobs, long B, const float* audio, const float* knobs, long P,
                           long lead, long T, const float* target, const LossSpec& spec) {
	std::vector<GpuTier*> ts;
	std::optional<prof::Scope> ps(std::in_place, &prof::phaseNs[prof::BEGIN]);
	for (const StepJob& j : jobs) {
		ts.push_back(&gpuTierOf(j.tier));
		ts.back()->begin(B, j.w, audio, knobs, P, true);
		ts.back()->beginLoss(spec, target, lead, T);
	}
	ps.emplace(&prof::phaseNs[prof::RUN]);
	runTogether(ts, &GpuTier::stepGroupsWithLoss);
	ps.emplace(&prof::phaseNs[prof::FIN]);
	double total = 0;
	for (GpuTier* t : ts) total += t->lossResult();
	bool finite = true;
	for (GpuTier* t : ts) finite = (!t->half() || t->gradientFinite()) && finite;
	for (GpuTier* t : ts) t->endLoss();
	if (!finite) { // a half-precision overflow: redo the step in float32
		for (GpuTier* t : ts) t->forceFp32(true);
		const double again = stepTogetherGpuLoss(jobs, B, audio, knobs, P, lead, T, target, spec);
		for (GpuTier* t : ts) t->forceFp32(false);
		return again;
	}
	for (size_t k = 0; k < ts.size(); k++) ts[k]->endBackward(jobs[k].grad);
	return total;
}

std::vector<double> forwardTogetherGpuLoss(const std::vector<ForwardJob>& jobs, long B, const float* audio, const float* knobs,
                                           long P, long lead, long T, const float* target, const LossSpec& spec) {
	std::vector<GpuTier*> ts;
	for (const ForwardJob& j : jobs) {
		ts.push_back(&gpuTierOf(j.tier));
		ts.back()->begin(B, j.w, audio, knobs, P);
		ts.back()->beginLoss(spec, target, lead, T);
	}
	runTogether(ts, &GpuTier::forwardLossGroups);
	std::vector<double> loss;
	for (size_t k = 0; k < ts.size(); k++) {
		ts[k]->endForward();
		std::memcpy(jobs[k].y, ts[k]->y(), static_cast<size_t>(B) * ts[k]->length() * sizeof(float));
		loss.push_back(ts[k]->lossResult());
		ts[k]->endLoss();
	}
	return loss;
}

void forwardTogether(const std::vector<ForwardJob>& jobs, long B, const float* audio, const float* knobs, long P) {
	std::vector<GpuTier*> ts;
	for (const ForwardJob& j : jobs) {
		ts.push_back(&gpuTierOf(j.tier));
		ts.back()->begin(B, j.w, audio, knobs, P);
	}
	runTogether(ts, &GpuTier::forwardGroups);
	for (size_t k = 0; k < ts.size(); k++) {
		ts[k]->endForward();
		std::memcpy(jobs[k].y, ts[k]->y(), static_cast<size_t>(B) * ts[k]->length() * sizeof(float));
	}
}

} // namespace pnam::gpu
