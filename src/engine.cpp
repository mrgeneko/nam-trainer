// SPDX-License-Identifier: MIT
#include "engine.h"
#include "profile.h"

#include <algorithm>
#include <optional>
#include <cstdlib>
#include <future>

#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif
#ifdef PNAM_WITH_GPU
#include "gpu_tier.h"
#endif

namespace pnam {

void flushDenormals() {
#if defined(__x86_64__) || defined(_M_X64)
	_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
	_mm_setcsr(_mm_getcsr() | 0x0040); // denormals-are-zero
#elif defined(__aarch64__)
	unsigned long long fpcr;
	__asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
	fpcr |= 1ULL << 24;
	__asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#endif
}

namespace {
std::unique_ptr<Tier> makeEngineTier(bool gpu, const Layout& lo, size_t T, size_t capacity = 1) {
	if (!gpu) return makeTier(lo, T);
#ifdef PNAM_WITH_GPU
	return pnam::gpu::makeGpuTier(lo, T, capacity);
#else
	throw std::runtime_error("--device vulkan: this build has no Vulkan tier (configure with -DPNAM_GPU=ON)");
#endif
}
} // namespace

Engine::Engine(std::vector<Layout> tiers, int threads, bool gpu, bool gpuHalf)
    : lo_(std::move(tiers)), gpu_(gpu), go_(std::max(1, threads) + 1), done_(std::max(1, threads) + 1) {
#ifdef PNAM_WITH_GPU
	if (gpu) gpu::setHalfTraining(gpuHalf);
#endif
	(void)gpuHalf;
	for (int i = 0; i < std::max(1, threads); i++) workers_.push_back(std::make_unique<Worker>());
	for (auto& w : workers_) w->thread = std::thread([this, p = w.get()] { loop(*p); });
}

Engine::~Engine() {
	stop_ = true;
	go_.arrive_and_wait();
	for (auto& w : workers_) w->thread.join();
}

void Engine::loop(Worker& wk) {
	flushDenormals();
	while (true) {
		go_.arrive_and_wait();
		if (stop_) break;
		long i;
		while ((i = next_.fetch_add(1)) < jobCount_) {
			try {
				job_(wk, i);
			} catch (...) {
				std::lock_guard<std::mutex> g(errorMutex_);
				if (!error_) error_ = std::current_exception();
			}
		}
		done_.arrive_and_wait();
	}
}

void Engine::parallel(long count, std::function<void(Worker&, long)> job) {
	job_ = std::move(job);
	jobCount_ = count;
	next_ = 0;
	go_.arrive_and_wait();
	done_.arrive_and_wait();
	if (error_) {
		auto e = error_;
		error_ = nullptr;
		std::rethrow_exception(e);
	}
}

Tier& Engine::batchTier(int i, long T, long B) {
	auto& slot = batchTiers_[{i, T}];
	if (!slot.tier || slot.cap < B) {
		slot.tier = makeEngineTier(gpu_, lo_[i], static_cast<size_t>(T), static_cast<size_t>(B));
		slot.cap = B;
	}
	return *slot.tier;
}

void Engine::gpuForward(int i, const float* w, long B, long N, const float* audio, const float* knobs, float* y) {
	const long P = lo_[i].P;
	const auto it = batchTiers_.find({i, N});
	const long chunk = it != batchTiers_.end() && it->second.tier ? it->second.cap : GPU_FORWARD_CHUNK;
	for (long s = 0; s < B; s += chunk) {
		const long m = std::min(chunk, B - s);
		batchTier(i, N, m).forwardBatch(m, w, audio + s * N, knobs + s * P, P, y + s * N);
	}
}

void Engine::gpuForwardAll(const std::vector<std::vector<float>>& w, long B, long N, const float* audio,
                           const float* knobs, std::vector<std::vector<float>>& ys) {
#ifdef PNAM_WITH_GPU
	const int NT = static_cast<int>(lo_.size());
	const long P = lo_[0].P;
	long chunk = 0;
	for (int i = 0; i < NT; i++)
		if (const auto it = batchTiers_.find({i, N}); it != batchTiers_.end() && it->second.tier)
			chunk = chunk ? std::min(chunk, it->second.cap) : it->second.cap;
	if (!chunk) chunk = GPU_FORWARD_CHUNK;
	for (long s = 0; s < B; s += chunk) {
		const long m = std::min(chunk, B - s);
		std::vector<gpu::ForwardJob> jobs;
		for (int i = 0; i < NT; i++) jobs.push_back({&batchTier(i, N, m), w[i].data(), ys[i].data() + s * N});
		gpu::forwardTogether(jobs, m, audio + s * N, knobs + s * P, P);
	}
#else
	(void)w, (void)B, (void)N, (void)audio, (void)knobs, (void)ys;
#endif
}

Tier& Engine::tier(Worker& wk, int i, long T) {
	auto& slot = wk.tiers[{i, T}];
	if (!slot) slot = makeEngineTier(gpu_, lo_[i], static_cast<size_t>(T));
	return *slot;
}

std::vector<Target> Engine::prepare(const Batch& b, const LossConfig& cfg) {
	std::vector<Target> t(b.B);
	parallel(b.B, [&](Worker& wk, long e) { wk.loss.prepare(cfg, &b.target[e * b.T], b.T, t[e]); });
	return t;
}

// the mean over the batch of the pre-emphasised targets' energies (what meanEnergy() gives, without the spectra)
double meanTargetEnergy(const Batch& b, const LossConfig& cfg) {
	const float c = cfg.preEmph > 0 ? cfg.preEmph : 0.f;
	const long skip = cfg.preEmph > 0 ? 1 : 0;
	double sum = 0;
	for (long e = 0; e < b.B; e++) {
		const float* t = &b.target[e * b.T];
		for (long i = 0; i + skip < b.T; i++) {
			const float v = t[i + skip] - c * t[i];
			sum += static_cast<double>(v) * v;
		}
	}
	return sum / static_cast<double>(b.B);
}

static double meanEnergy(const std::vector<Target>& t) {
	double s = 0;
	for (const auto& x : t) s += x.energy;
	return s / static_cast<double>(t.size());
}

double Engine::step(const std::vector<std::vector<float>>& w, const Batch& b, const LossConfig& cfg,
                    std::vector<std::vector<float>>& grad, const std::vector<char>& frozen) {
	prof::Scope profStep(&prof::phaseNs[prof::STEP]);
	const int NT = static_cast<int>(lo_.size()), P = lo_[0].P;
#ifdef PNAM_WITH_GPU
	if (gpu_ && std::none_of(frozen.begin(), frozen.end(), [](char f) { return f != 0; })) {
		// GPU: every tier over the whole minibatch in one submission per pass, sharing each kernel launch and barrier.
		// The loss targets are prepared on the worker threads while the GPU runs the forward pass (nothing else uses
		// the workers until the loss, which waits for them).
		std::future<std::vector<Target>> prepared;
		std::vector<Target> targets;
		double me = 0;
		grad.resize(NT);
		std::vector<double> loss(static_cast<size_t>(NT) * b.B, 0);
		const long N = b.lead + b.T;
		for (int i = 0; i < NT; i++) grad[i].assign(lo_[i].total, 0.f);
		if (b.B <= 64 && !std::getenv("PNAM_CPU_LOSS")) {
			// the loss on the GPU too: forward, loss and backward in one submission (PNAM_CPU_LOSS=1: the CPU loss below).
			// A step whose activations do not fit one device buffer (4 GiB: batch 64 of 48000 samples does not) is split
			// into sub-batches; the loss divides by the whole batch's size and mean target energy, which they are given.
			long m = b.B;
			for (int i = 0; i < NT; i++) {
				auto it = maxExamples_.find({i, N});
				if (it == maxExamples_.end())
					it = maxExamples_.emplace(std::make_pair(i, N), gpu::maxExamples(lo_[i], static_cast<size_t>(N))).first;
				m = std::min(m, it->second);
			}
			if (const char* e = std::getenv("PNAM_GPU_MAX_EXAMPLES")) m = std::max(1L, std::min(m, std::atol(e))); // (tests)
			gpu::LossSpec spec{cfg.mse, cfg.preEmph, cfg.floor, cfg.mrstftWeight};
			const long parts = (b.B + m - 1) / m, per = (b.B + parts - 1) / parts;
			if (parts > 1) {
				spec.batchTotal = b.B;
				prof::Scope profTgt(&prof::phaseNs[prof::TGT]);
				spec.meanEnergy = b.meanEnergy >= 0 ? b.meanEnergy : meanTargetEnergy(b, cfg);
			}
			double total = 0;
			for (long s = 0; s < b.B; s += per) {
				const long mm = std::min(per, b.B - s);
				std::vector<gpu::StepJob> jobs;
				for (int i = NT - 1; i >= 0; i--) // widest tier first
					jobs.push_back({&batchTier(i, N, mm), w[i].data(), grad[i].data()});
				total += gpu::stepTogetherGpuLoss(jobs, mm, b.audio.data() + s * N, b.knobs.data() + s * P, P, b.lead, b.T,
				                                  b.target.data() + s * b.T, spec);
			}
			return total;
		}
		std::vector<gpu::StepJob> jobs;
		for (int i = NT - 1; i >= 0; i--) // widest tier first, as below
			jobs.push_back({&batchTier(i, N, b.B), w[i].data(), grad[i].data()});
		prepared = std::async(std::launch::async, [&] { return prepare(b, cfg); });
		gpu::stepTogether(jobs, b.B, b.audio.data(), b.knobs.data(), P,
		                  [&](const std::vector<const float*>& y, const std::vector<float*>& dy) {
			                  if (prepared.valid()) { // (the loss is called again if the step is redone in float32)
				                  targets = prepared.get();
				                  me = meanEnergy(targets);
			                  }
			                  // the examples' losses run on the worker threads, each with its own loss state
			                  parallel(static_cast<long>(NT) * b.B, [&](Worker& wk, long task) {
				                  const long k = task / b.B, e = task % b.B;
				                  const int i = NT - 1 - static_cast<int>(k);
				                  const float* ye = y[k] + e * N;
				                  float* de = dy[k] + e * N;
				                  std::fill(de, de + b.lead, 0.f);
				                  loss[static_cast<size_t>(i) * b.B + e] =
				                      wk.loss.eval(cfg, ye + b.lead, b.T, targets[e], me, b.B, de + b.lead);
			                  });
		                  });
		double total = 0;
		for (double l : loss) total += l;
		return total;
	}
#endif
	const auto targets = prepare(b, cfg);
	const double me = meanEnergy(targets);
	std::vector<std::vector<float>> g(static_cast<size_t>(NT) * b.B);
	std::vector<double> loss(static_cast<size_t>(NT) * b.B, 0);
	parallel(static_cast<long>(NT) * b.B, [&](Worker& wk, long task) {
		const int i = NT - 1 - static_cast<int>(task / b.B); // widest tier first
		const long e = task % b.B;
		const size_t slot = static_cast<size_t>(i) * b.B + e;
		g[slot].assign(lo_[i].total, 0.f);
		const long N = b.lead + b.T;
		if (!frozen.empty() && frozen[i]) {
			std::vector<float> y(N);
			tier(wk, i, N).forward(w[i].data(), b.input(e), &b.knobs[e * P], y.data());
			loss[slot] = wk.loss.eval(cfg, y.data() + b.lead, b.T, targets[e], me, b.B, nullptr);
			return;
		}
		LossFn fn = [&](const float* y, float* dy) {
			std::fill(dy, dy + b.lead, 0.f);
			return wk.loss.eval(cfg, y + b.lead, b.T, targets[e], me, b.B, dy + b.lead);
		};
		loss[slot] = tier(wk, i, N).step(w[i].data(), b.input(e), &b.knobs[e * P], fn, g[slot].data(),
		                                   nullptr);
	});
	grad.resize(NT);
	double total = 0;
	for (int i = 0; i < NT; i++) {
		grad[i].assign(lo_[i].total, 0.f);
		for (int e = 0; e < b.B; e++) {
			const size_t slot = static_cast<size_t>(i) * b.B + e;
			for (size_t k = 0; k < lo_[i].total; k++) grad[i][k] += g[slot][k];
			total += loss[slot];
		}
	}
	return total;
}

EvalResult Engine::evaluate(const std::vector<std::vector<float>>& w, const Batch& b, const LossConfig& cfg) {
#ifdef PNAM_WITH_GPU
	if (gpu_ && b.B > 0 && !std::getenv("PNAM_CPU_LOSS")) {
		// GPU: forward and loss on the device, in chunks of the batch tiers' capacity (each part is given the whole
		// batch's size and mean target energy); the raw ESR is a plain sum on the worker threads
		const int NT = static_cast<int>(lo_.size()), P = lo_[0].P;
		const long N = b.lead + b.T;
		std::vector<std::vector<float>> ys(NT);
		for (auto& y : ys) y.resize(static_cast<size_t>(b.B) * N);
		long chunk = 0;
		for (int i = 0; i < NT; i++)
			if (const auto it = batchTiers_.find({i, N}); it != batchTiers_.end() && it->second.tier)
				chunk = chunk ? std::min(chunk, it->second.cap) : it->second.cap;
		if (!chunk) chunk = GPU_FORWARD_CHUNK;
		chunk = std::min<long>(chunk, 64);
		gpu::LossSpec spec{cfg.mse, cfg.preEmph, cfg.floor, cfg.mrstftWeight};
		spec.batchTotal = b.B;
		spec.meanEnergy = b.meanEnergy >= 0 ? b.meanEnergy : meanTargetEnergy(b, cfg);
		EvalResult r;
		r.loss.assign(NT, 0);
		r.esr.assign(NT, 0);
		r.num.assign(NT, 0);
		{
			prof::Scope pf(&prof::phaseNs[prof::VFWD]);
			for (long s0 = 0; s0 < b.B; s0 += chunk) {
				const long m = std::min(chunk, b.B - s0);
				std::vector<gpu::ForwardJob> jobs;
				for (int i = 0; i < NT; i++) jobs.push_back({&batchTier(i, N, m), w[i].data(), ys[i].data() + s0 * N});
				const auto l = gpu::forwardTogetherGpuLoss(jobs, m, b.audio.data() + s0 * N, b.knobs.data() + s0 * P, P, b.lead,
				                                           b.T, b.target.data() + s0 * b.T, spec);
				for (int i = 0; i < NT; i++) r.loss[i] += l[i];
			}
		}
		prof::Scope pl(&prof::phaseNs[prof::VLOSS]);
		std::vector<double> rawE(b.B, 0), sse(static_cast<size_t>(NT) * b.B, 0);
		parallel(b.B, [&](Worker&, long e) {
			double raw = 0;
			for (long t = 0; t < b.T; t++) raw += static_cast<double>(b.target[e * b.T + t]) * b.target[e * b.T + t];
			rawE[e] = raw;
		});
		parallel(static_cast<long>(NT) * b.B, [&](Worker&, long task) {
			const int i = static_cast<int>(task / b.B);
			const long e = task % b.B;
			const float* y = &ys[i][e * N] + b.lead;
			double num = 0;
			for (long t = 0; t < b.T; t++) {
				const double d = static_cast<double>(y[t]) - b.target[e * b.T + t];
				num += d * d;
			}
			sse[task] = num;
		});
		double rawMean = 0;
		for (double x : rawE) rawMean += x;
		for (double x : rawE) r.energy += x;
		rawMean /= b.B;
		for (int i = 0; i < NT; i++)
			for (int e = 0; e < b.B; e++) {
				const double num = sse[static_cast<size_t>(i) * b.B + e];
				r.num[i] += num;
				r.esr[i] += num / std::max(rawE[e], static_cast<double>(cfg.floor) * rawMean + 1e-12) / b.B;
			}
		return r;
	}
#endif
	// with the GPU, the targets are prepared on the worker threads while it runs the forward passes
	auto prepared = std::async(gpu_ ? std::launch::async : std::launch::deferred, [&] { return prepare(b, cfg); });
	const int NT = static_cast<int>(lo_.size()), P = lo_[0].P;
	std::vector<double> loss(static_cast<size_t>(NT) * b.B, 0), esr(loss), sse(loss);
	const long N = b.lead + b.T;
	// GPU: every tier's outputs first, batched; the CPU runs each example's forward in its task below
	std::vector<std::vector<float>> ys(gpu_ ? NT : 0);
	if (gpu_) {
		for (auto& y : ys) y.resize(static_cast<size_t>(b.B) * N);
		prof::Scope pf(&prof::phaseNs[prof::VFWD]);
		gpuForwardAll(w, b.B, N, b.audio.data(), b.knobs.data(), ys);
	}
	std::optional<prof::Scope> pw(std::in_place, &prof::phaseNs[prof::VPREP]);
	const auto targets = prepared.get();
	pw.emplace(&prof::phaseNs[prof::VLOSS]);
	const double me = meanEnergy(targets);
	double rawMean = 0;
	for (const auto& t : targets) rawMean += t.rawEnergy;
	rawMean /= b.B;
	parallel(static_cast<long>(NT) * b.B, [&](Worker& wk, long task) {
		const int i = static_cast<int>(task / b.B);
		const long e = task % b.B;
		std::vector<float> all;
		const float* y;
		if (gpu_) {
			y = &ys[i][e * N] + b.lead;
		} else {
			all.resize(N);
			tier(wk, i, N).forward(w[i].data(), b.input(e), &b.knobs[e * P], all.data());
			y = all.data() + b.lead;
		}
		loss[task] = wk.loss.eval(cfg, y, b.T, targets[e], me, b.B, nullptr);
		double num = 0;
		for (long t = 0; t < b.T; t++) {
			const double d = static_cast<double>(y[t]) - targets[e].raw[t];
			num += d * d;
		}
		const double den = std::max(targets[e].rawEnergy, static_cast<double>(cfg.floor) * rawMean + 1e-12);
		esr[task] = num / den;
		sse[task] = num;
	});
	EvalResult r;
	r.loss.assign(NT, 0);
	r.esr.assign(NT, 0);
	r.num.assign(NT, 0);
	for (const auto& t : targets) r.energy += t.rawEnergy;
	for (int i = 0; i < NT; i++)
		for (int e = 0; e < b.B; e++) {
			r.num[i] += sse[static_cast<size_t>(i) * b.B + e];
			r.loss[i] += loss[static_cast<size_t>(i) * b.B + e];
			r.esr[i] += esr[static_cast<size_t>(i) * b.B + e] / b.B;
		}
	return r;
}

void Engine::forward(int i, const std::vector<float>& w, const Batch& b, std::vector<float>& out) {
	const int P = lo_[i].P;
	out.resize(static_cast<size_t>(b.B) * b.T);
	if (gpu_) {
		const long N = b.lead + b.T;
		std::vector<float> all(static_cast<size_t>(b.B) * N);
		gpuForward(i, w.data(), b.B, N, b.audio.data(), b.knobs.data(), all.data());
		for (long e = 0; e < b.B; e++) std::copy(&all[e * N] + b.lead, &all[e * N] + N, &out[e * b.T]);
		return;
	}
	parallel(b.B, [&](Worker& wk, long e) {
		std::vector<float> all(b.lead + b.T);
		tier(wk, i, b.lead + b.T).forward(w.data(), b.input(e), &b.knobs[e * P], all.data());
		std::copy(all.begin() + b.lead, all.end(), &out[e * b.T]);
	});
}

std::vector<float> Engine::render(int i, const std::vector<float>& w, const std::vector<float>& audio,
                                  const std::vector<float>& knobs) {
	const long n = static_cast<long>(audio.size());
	const long hist = historyLength();
	const long block = 32768, len = hist + block;
	std::vector<float> out(n);
	const long blocks = (n + block - 1) / block;
	// Block k's input, written to x[0, len); returns the input position of x[0], so that out[t] = y[t - offset].
	// Blocks whose history reaches before the signal must start from the true zero state, which differs from feeding
	// zeros through the biases: those run from sample 0 instead.
	auto blockInput = [&](long k, float* x) -> long {
		const long start = k * block;   // first output sample of this block
		const long from = start - hist; // may be negative
		const long offset = from < 0 ? 0 : from;
		for (long t = 0; t < len; t++) {
			const long s = offset + t;
			x[t] = s < n ? audio[s] : 0.f;
		}
		return offset;
	};
	auto blockOutput = [&](long k, long offset, const float* y) {
		for (long t = k * block; t < std::min(n, (k + 1) * block); t++) out[t] = y[t - offset];
	};
	if (gpu_) {
		// all blocks batched; every block uses the same knobs
		const long P = lo_[i].P;
		std::vector<float> X(static_cast<size_t>(blocks) * len), Y(X.size()), K(static_cast<size_t>(blocks) * P);
		std::vector<long> offsets(blocks);
		for (long k = 0; k < blocks; k++) {
			offsets[k] = blockInput(k, &X[k * len]);
			std::copy(knobs.begin(), knobs.begin() + P, &K[k * P]);
		}
		gpuForward(i, w.data(), blocks, len, X.data(), K.data(), Y.data());
		for (long k = 0; k < blocks; k++) blockOutput(k, offsets[k], &Y[k * len]);
		return out;
	}
	parallel(blocks, [&](Worker& wk, long k) {
		std::vector<float> x(len), y(len);
		const long offset = blockInput(k, x.data());
		tier(wk, i, len).forward(w.data(), x.data(), knobs.data(), y.data());
		blockOutput(k, offset, y.data());
	});
	return out;
}


std::vector<std::vector<float>> Engine::renderMany(int i, const std::vector<float>& w, const std::vector<float>& audio,
                                                    const std::vector<std::vector<float>>& knobs) {
	const long n = static_cast<long>(audio.size());
	const long P = lo_[i].P;
	const long hist = historyLength();
	const long block = 32768, len = hist + block;
	const long blocks = (n + block - 1) / block;
	const long corners = static_cast<long>(knobs.size());
	for (const auto& k : knobs)
		if (static_cast<long>(k.size()) < P) throw std::runtime_error("renderMany: a knob vector is shorter than the model's parameter count");
	std::vector<std::vector<float>> out(corners, std::vector<float>(n));
	if (n == 0 || corners == 0) return out;
	// the input of block k and where its x[0] sits in the signal (the same rule as render(): a block whose history reaches
	// before the signal starts from sample 0, which is the true zero state)
	auto blockInput = [&](long k, float* x) -> long {
		const long from = k * block - hist;
		const long offset = from < 0 ? 0 : from;
		for (long t = 0; t < len; t++) {
			const long s = offset + t;
			x[t] = s < n ? audio[s] : 0.f;
		}
		return offset;
	};
	auto blockOutput = [&](std::vector<float>& dst, long k, long offset, const float* y) {
		for (long t = k * block; t < std::min(n, (k + 1) * block); t++) dst[t] = y[t - offset];
	};
	if (gpu_) {
		// the input blocks are shared by every corner; chunk the corners to bound the host buffers
		const long perChunk = std::max<long>(1, (256L << 20) / (static_cast<long>(sizeof(float)) * len * blocks));
		std::vector<float> xb(static_cast<size_t>(blocks) * len);
		std::vector<long> offsets(blocks);
		for (long k = 0; k < blocks; k++) offsets[k] = blockInput(k, &xb[k * len]);
		for (long c0 = 0; c0 < corners; c0 += perChunk) {
			const long cn = std::min(perChunk, corners - c0);
			std::vector<float> X(static_cast<size_t>(cn) * blocks * len), Y(X.size()), K(static_cast<size_t>(cn) * blocks * P);
			for (long c = 0; c < cn; c++)
				for (long k = 0; k < blocks; k++) {
					const long e = c * blocks + k;
					std::copy(&xb[k * len], &xb[k * len] + len, &X[e * len]);
					std::copy(knobs[c0 + c].begin(), knobs[c0 + c].begin() + P, &K[e * P]);
				}
			gpuForward(i, w.data(), cn * blocks, len, X.data(), K.data(), Y.data());
			for (long c = 0; c < cn; c++)
				for (long k = 0; k < blocks; k++) blockOutput(out[c0 + c], k, offsets[k], &Y[(c * blocks + k) * len]);
		}
		return out;
	}
	parallel(corners * blocks, [&](Worker& wk, long e) {
		const long c = e / blocks, k = e % blocks;
		std::vector<float> x(len), y(len);
		const long offset = blockInput(k, x.data());
		tier(wk, i, len).forward(w.data(), x.data(), knobs[c].data(), y.data());
		blockOutput(out[c], k, offset, y.data());
	});
	return out;
}

} // namespace pnam
