// SPDX-License-Identifier: MIT
// Thread pool and batch-level operations. One example (per tier) is one task; per-example gradients are summed in a
// fixed order, so results do not depend on the thread count or on scheduling.
#pragma once
#include <atomic>
#include <barrier>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "loss.h"
#include "model.h"

namespace pnam {

// batch of B segments of length T
struct Batch {
	int B = 0;
	long T = 0;    // scored samples per example
	long lead = 0; // input samples before them, so the first scored output has its full history
	std::vector<float> audio, target, knobs; // [B*(lead+T)], [B*T], [B*P]
	double meanEnergy = -1; // the mean over the batch of its pre-emphasised targets' energies, if known (meanTargetEnergy())
	const float* input(long e) const { return &audio[e * (lead + T)]; }
};
// The mean over the batch of the pre-emphasised targets' energies (the loss's floor is relative to it)
double meanTargetEnergy(const Batch& b, const LossConfig& cfg);

struct EvalResult {
	std::vector<double> loss; // per tier: batch loss
	std::vector<double> esr;  // per tier: mean per-example ESR (no pre-emphasis)
	std::vector<double> num;  // per tier: summed squared error of the batch
	double energy = 0;        // summed target energy of the batch
};

class Engine {
public:
	// gpu: Vulkan tiers (build with PNAM_GPU=ON). gpuHalf: their training steps keep activations and gradients in half
	// precision (gpu::setHalfTraining; even widths only, validation stays float32)
	Engine(std::vector<Layout> tiers, int threads, bool gpu = false, bool gpuHalf = false);
	~Engine();
	int threads() const { return static_cast<int>(workers_.size()); }
	const std::vector<Layout>& layouts() const { return lo_; }

	// Returns the loss summed over tiers; grad[i] is resized to tier i's weight count.
	double step(const std::vector<std::vector<float>>& w, const Batch& b, const LossConfig& cfg,
	            std::vector<std::vector<float>>& grad, const std::vector<char>& frozen = {});
	EvalResult evaluate(const std::vector<std::vector<float>>& w, const Batch& b, const LossConfig& cfg);
	// forward of one tier over the batch
	void forward(int tier, const std::vector<float>& w, const Batch& b, std::vector<float>& out);
	// causal forward of one tier over audio of any length (same as one pass with zero history)
	std::vector<float> render(int tier, const std::vector<float>& w, const std::vector<float>& audio,
	                          const std::vector<float>& knobs);
	// render() for several knob vectors over the same audio, every (knob vector, block) pair batched together (on the GPU
	// in as few submissions as the buffers allow). out[k] is what render(tier, w, audio, knobs[k]) returns, to float rounding.
	std::vector<std::vector<float>> renderMany(int tier, const std::vector<float>& w, const std::vector<float>& audio,
	                                           const std::vector<std::vector<float>>& knobs);

private:
	struct Worker {
		std::map<std::pair<int, long>, std::unique_ptr<Tier>> tiers;
		LossWork loss;
		std::thread thread;
	};
	std::vector<Layout> lo_;
	bool gpu_ = false;
	// GPU batch tiers, one per (tier, length), with room for the largest batch seen so far
	struct BatchSlot {
		std::unique_ptr<Tier> tier;
		long cap = 0;
	};
	std::map<std::pair<int, long>, BatchSlot> batchTiers_;
	std::map<std::pair<int, long>, long> maxExamples_; // per (tier, length): examples one GPU step takes (buffer limit)
	std::vector<std::unique_ptr<Worker>> workers_;
	std::barrier<> go_, done_;
	std::function<void(Worker&, long)> job_;
	long jobCount_ = 0;
	std::atomic<long> next_{0};
	bool stop_ = false;
	std::mutex errorMutex_;
	std::exception_ptr error_;

	void parallel(long count, std::function<void(Worker&, long)> job);
	void loop(Worker& wk);
	Tier& tier(Worker& wk, int i, long T);
	Tier& batchTier(int i, long T, long B);
	// GPU: forward of tier i over B examples of length N (audio[e*N], knobs[e*P]) into y[e*N], in chunks no larger
	// than the batch tier already allocated for that length (or GPU_FORWARD_CHUNK if there is none yet)
	void gpuForward(int i, const float* w, long B, long N, const float* audio, const float* knobs, float* y);
	// GPU: the same for every tier at once (ys[i] for tier i), one submission per chunk
	void gpuForwardAll(const std::vector<std::vector<float>>& w, long B, long N, const float* audio, const float* knobs,
	                   std::vector<std::vector<float>>& ys);
	static constexpr long GPU_FORWARD_CHUNK = 16;
	std::vector<Target> prepare(const Batch& b, const LossConfig& cfg);
};

// flush denormals to zero on the calling thread
void flushDenormals();

} // namespace pnam
