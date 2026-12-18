// Gradient and loss of one batched step on a trained checkpoint, written to a file: run it with and without
// HALF=1 (real half storage) and compare with half_cmp. Usage: half_probe <ckpt> <tier> <out.bin> [B=8] [T=44100] [seed=1]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "checkpoint.h"
#include "gpu_tier.h"
#include "model.h"

using namespace pnam;

int main(int argc, char** argv) {
	if (argc < 4) return 2;
	const Checkpoint ck = loadCheckpoint(argv[1]);
	const int ti = std::atoi(argv[2]);
	const long B = argc > 4 ? std::atol(argv[4]) : 8, T = argc > 5 ? std::atol(argv[5]) : 44100;
	std::mt19937 rng(argc > 6 ? std::atoi(argv[6]) : 1);
	const int C = ck.widths[ti];
	Layout lo(C, ck.numParams, ck.condHidden);
	const std::vector<float>& w = ck.model[ti];
	const long lead = historyLength(), N = lead + T, P = lo.P;
	std::uniform_real_distribution<float> U(0.f, 1.f);
	std::normal_distribution<float> G(0.f, 1.f);
	std::vector<float> audio(B * N), knobs(B * P);
	// guitar-like input: filtered noise bursts with a decaying envelope, peak about 0.5
	for (long e = 0; e < B; e++) {
		float lp = 0, env = 0;
		for (long t = 0; t < N; t++) {
			if (t % 6000 == 0) env = 0.5f + 0.5f * U(rng);
			env *= 0.9997f;
			lp += 0.15f * (G(rng) - lp);
			audio[e * N + t] = 0.8f * env * std::max(-1.f, std::min(1.f, lp * 1.5f));
		}
	}
	for (auto& k : knobs) k = U(rng);
	if (std::getenv("HALF")) gpu::setHalfTraining(true);
	auto tier = gpu::makeGpuTier(lo, T + lead, B);
	std::vector<float> y0(B * N), target(B * N), grad(lo.total, 0.f);
	tier->forwardBatch(B, w.data(), audio.data(), knobs.data(), P, y0.data());
	// the "target": the fp32 output plus noise at the level of a trained model's residual (ESR about 0.02, or RES= the residual amplitude relative to the signal: 0.07 is ESR 0.005)
	double ms = 0;
	for (long e = 0; e < B; e++)
		for (long t = lead; t < N; t++) ms += double(y0[e * N + t]) * y0[e * N + t];
	const float noise = static_cast<float>((std::getenv("RES") ? std::atof(std::getenv("RES")) : 0.14) * std::sqrt(ms / (static_cast<double>(B) * T)));
	for (size_t i = 0; i < target.size(); i++) target[i] = y0[i] + noise * G(rng);
	const double gs = std::getenv("GRAD_SCALE") ? std::atof(std::getenv("GRAD_SCALE")) : 1.0;
	double lossSum = 0;
	std::vector<float> yTrain(B * N);
	auto loss = [&](const float* y, float* dy) {
		std::copy(y, y + B * N, yTrain.begin()); // the output of the training pass itself (half when HALF=1)
		// mean squared error over the window (not the ESR of the trainer; the gradient scale is what matters here)
		double e2 = 0;
		for (long e = 0; e < B; e++)
			for (long t = 0; t < N; t++) {
				const double d = y[e * N + t] - target[e * N + t];
				e2 += d * d;
				dy[e * N + t] = t < lead ? 0.f : static_cast<float>(gs * 2.0 * d / (static_cast<double>(B) * T));
			}
		lossSum = e2 / (static_cast<double>(B) * T);
	};
	tier->stepBatch(B, w.data(), audio.data(), knobs.data(), P, loss, grad.data());
	for (auto& g : grad) g = static_cast<float>(g / gs);
	std::FILE* f = std::fopen(argv[3], "wb");
	std::fwrite(&lossSum, sizeof lossSum, 1, f);
	std::fwrite(yTrain.data(), sizeof(float), yTrain.size(), f);
	std::fwrite(grad.data(), sizeof(float), grad.size(), f);
	std::fclose(f);
	std::printf("C=%d params=%zu loss %.6g\n", C, grad.size(), lossSum);
	std::printf("layout: rech %zu head %zu L22 conv %zu convb %zu mix %zu l1 %zu l1b %zu filmb %zu film %zu\n", lo.rech, lo.head,
	            lo.l[22].conv, lo.l[22].convb, lo.l[22].mix, lo.l[22].l1, lo.l[22].l1b, lo.l[22].filmb, lo.l[22].film);
	if (std::getenv("TOP")) { // the five parameters with the largest gradient
		std::vector<size_t> ix(grad.size());
		for (size_t i = 0; i < ix.size(); i++) ix[i] = i;
		std::partial_sort(ix.begin(), ix.begin() + 8, ix.end(), [&](size_t a, size_t b) { return std::fabs(grad[a]) > std::fabs(grad[b]); });
		for (int k = 0; k < 8; k++) std::printf("  top %zu: %.4g\n", ix[k], grad[ix[k]]);
	}
}
