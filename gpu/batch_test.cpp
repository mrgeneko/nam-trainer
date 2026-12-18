// Batched GPU tier against the CPU tier: each example's loss, and the gradient summed over the batch.
#include <cmath>
#include <cstdio>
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
	for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs(static_cast<double>(a[i]) - b[i]));
	return m;
}

int main() {
	struct Cfg { const char* name; Layout lo; };
	const Cfg cfgs[] = {
	    {"plain C=8 H=8", Layout(8, 8, 8)},
	    {"no-enc C=8 H=0", Layout(8, 8, 0)},
	    {"bounds C=8 H=8", Layout(8, 8, 8, 0.2f, 2.f, 3.f)},
	    {"wide C=16 H=16", Layout(16, 8, 16)},
    {"max C=32 H=8", Layout(32, 8, 8)},
	    // the widths parametric models train at: 4 to 10
	    {"C=4 H=8", Layout(4, 8, 8)},
	    {"C=5 H=8", Layout(5, 8, 8)},
	    {"C=6 H=8 bounds", Layout(6, 8, 8, 0.2f, 2.f, 3.f)},
	    {"C=7 H=8", Layout(7, 8, 8)},
	    {"C=9 H=8", Layout(9, 8, 8)},
	    {"C=10 H=8", Layout(10, 8, 8)},
	};
	bool ok = true;
	for (const Cfg& cf : cfgs) {
		const Layout& lo = cf.lo;
		const size_t T = 1500;
		for (size_t B : {3u, 2u}) { // second pass reuses the tier with a smaller batch
			std::mt19937 rng(7 + static_cast<unsigned>(B));
			std::uniform_real_distribution<float> U(-1.f, 1.f);
			std::vector<float> w(lo.total), audio(B * T), knobs(B * lo.P), tgt(B * T);
			for (auto& v : w) v = 0.08f * U(rng);
			for (int l = 0; l < pnam::NL; l++)
				for (int r = 0; r < lo.C; r++) w[lo.l[l].filmb + r] += 1.f;
			w[lo.total - 1] = 1.f;
			for (auto& v : audio) v = 0.5f * U(rng);
			for (auto& v : knobs) v = 0.5f + 0.5f * U(rng);
			for (auto& v : tgt) v = 0.3f * U(rng);

			auto lossFor = [&](size_t e, const float* y, float* dy) {
				double s = 0;
				for (size_t t = 0; t < T; t++) {
					const float d = y[t] - tgt[e * T + t];
					s += static_cast<double>(d) * d;
					dy[t] = 2.f * d / T;
				}
				return s / T;
			};

			// CPU reference: one example at a time, gradients summed into one buffer
			auto cpu = pnam::makeTier(lo, T);
			std::vector<float> gCpu(lo.total, 0.f);
			std::vector<double> lCpu(B);
			for (size_t e = 0; e < B; e++)
				lCpu[e] = cpu->step(w.data(), &audio[e * T], &knobs[e * lo.P],
				                    [&](const float* y, float* dy) { return lossFor(e, y, dy); }, gCpu.data(), nullptr);

			// GPU: the whole batch in one call
			auto gpu = pnam::gpu::makeGpuTier(lo, T, B);
			{
				// warm-up step on the same tier with other data, so the checked step runs on stale buffers
				std::vector<float> a2(B * T), k2(B * lo.P), g2(lo.total, 0.f);
				for (auto& v : a2) v = 0.9f * U(rng);
				for (auto& v : k2) v = U(rng);
				gpu->stepBatch(static_cast<long>(B), w.data(), a2.data(), k2.data(), lo.P,
				               [&](const float* y, float* dy) {
					               for (size_t i = 0; i < B * T; i++) dy[i] = 0.5f * y[i];
				               },
				               g2.data());
			}
			std::vector<float> gGpu(lo.total, 0.f);
			std::vector<double> lGpu(B, 0.0);
			gpu->stepBatch(static_cast<long>(B), w.data(), audio.data(), knobs.data(), lo.P,
			               [&](const float* y, float* dy) {
				               for (size_t e = 0; e < B; e++) lGpu[e] = lossFor(e, y + e * T, dy + e * T);
			               },
			               gGpu.data());

			double lossErr = 0;
			for (size_t e = 0; e < B; e++)
				lossErr = std::fmax(lossErr, std::fabs(lGpu[e] - lCpu[e]) / std::fmax(1e-9, std::fabs(lCpu[e])));
			const double gMax = maxAbs(gCpu), gErr = maxDiff(gGpu, gCpu);
			const bool pass = lossErr < 1e-4 && gErr < 1e-3 * std::fmax(1.0, gMax);
			ok = ok && pass;
			std::printf("%-16s B=%zu T=%zu  loss rel=%.1e  grad max|err|=%.2e (|grad| %.2e)  %s\n", cf.name, B, T,
			            lossErr, gErr, gMax, pass ? "OK" : "FAILED");
		}
	}
	std::printf("%s\n", ok ? "PASSED" : "FAILED");
	return ok ? 0 : 1;
}
