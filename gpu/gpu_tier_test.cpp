// Tier-level parity: the GPU tier (gpu_tier.cpp) against the trainer's CPU tier (makeTier) on the same weights, audio,
// knobs and loss. Covers forward output, loss, and the full gradient in the export layout.
// Usage: PNAM_GPU_SHADERS=<folder with the .spv files> gpu_tier_test
#include <cmath>
#include <random>
#include <vector>

#include "gpu_tier.h"
#include "model.h"

using pnam::Layout;

static double maxAbs(const std::vector<float>& a) {
	double m = 0;
	for (float v : a) m = std::fmax(m, std::fabs(v));
	return m;
}
static double maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
	double m = 0;
	for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs((double)a[i] - b[i]));
	return m;
}

int main() {
	if (!pnam::gpu::available()) {
		std::printf("no Vulkan device or shaders (set PNAM_GPU_SHADERS)\n");
		return 2;
	}
	struct Cfg {
		const char* name;
		Layout lo;
	};
	const Cfg cfgs[] = {
	    {"plain  C=8 P=8 H=8", Layout(8, 8, 8)},
	    {"no-enc C=8 P=8 H=0", Layout(8, 8, 0)},
	    {"bounds C=8 P=8 H=8", Layout(8, 8, 8, 0.2f, 2.f, 3.f)},
	    {"wide  C=16 P=8 H=16", Layout(16, 8, 16)},
	};
	int failures = 0;
	for (const Cfg& cf : cfgs) {
		const Layout& lo = cf.lo;
		for (size_t T : {1500u, 3000u}) {
			std::mt19937 rng(static_cast<unsigned>(T) * 7 + lo.H);
			std::uniform_real_distribution<float> U(-1.f, 1.f);
			std::vector<float> w(lo.total), audio(T), knobs(lo.P), tgt(T);
			for (auto& v : w) v = 0.08f * U(rng);
			// FiLM gain near 1 and a positive head scale, as the trainer starts from
			for (int l = 0; l < pnam::NL; l++)
				for (int r = 0; r < lo.C; r++) w[lo.l[l].filmb + r] += 1.f;
			w[lo.total - 1] = 1.f;
			for (auto& v : audio) v = 0.5f * U(rng);
			for (auto& v : knobs) v = 0.5f + 0.5f * U(rng);
			for (auto& v : tgt) v = 0.3f * U(rng);

			auto lossFn = [&](const float* y, float* dy) {
				double s = 0;
				for (size_t t = 0; t < T; t++) {
					const float d = y[t] - tgt[t];
					s += static_cast<double>(d) * d;
					dy[t] = 2.f * d / static_cast<float>(T);
				}
				return s / static_cast<double>(T);
			};

			// CPU reference
			auto cpu = pnam::makeTier(lo, T);
			std::vector<float> gCpu(lo.total, 0.f), yCpu(T);
			const double lossCpu = cpu->step(w.data(), audio.data(), knobs.data(), lossFn, gCpu.data(), yCpu.data());
			// GPU tier
			auto gpu = pnam::gpu::makeGpuTier(lo, T);
			std::vector<float> gGpu(lo.total, 0.f), yGpu(T);
			const double lossGpu = gpu->step(w.data(), audio.data(), knobs.data(), lossFn, gGpu.data(), yGpu.data());
			// forward-only path too
			std::vector<float> yFwd(T);
			gpu->forward(w.data(), audio.data(), knobs.data(), yFwd.data());

			const double eY = std::fmax(maxDiff(yCpu, yGpu), maxDiff(yCpu, yFwd));
			const double mY = std::fmax(maxAbs(yCpu), 1e-6);
			const double eL = std::fabs(lossCpu - lossGpu) / std::fmax(lossCpu, 1e-12);
			const double eG = maxDiff(gCpu, gGpu);
			const double mG = maxAbs(gCpu);
			const bool ok = eY <= 1e-4 * std::fmax(1.0, mY) && eL < 1e-4 && eG <= 1e-3 * std::fmax(1.0, mG);
			if (!ok) failures++;
			std::printf("%s  T=%5zu  y max|err|=%.2e (|y| %.2f)  loss rel=%.1e  grad max|err|=%.2e (|grad| %.2e)  %s\n",
			            cf.name, T, eY, mY, eL, eG, mG, ok ? "OK" : "FAIL");
		}
	}
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
