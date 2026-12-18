#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "gpu_tier.h"
#include "model.h"
using pnam::Layout;
int main() {
	Layout lo(8, 8, 8);
	const size_t T = 44100;
	std::mt19937 rng(3);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::vector<float> w(lo.total), audio(T), knobs(lo.P), tgt(T), y(T), g(lo.total);
	for (auto& v : w) v = 0.08f * U(rng);
	for (int l = 0; l < pnam::NL; l++) for (int r = 0; r < lo.C; r++) w[lo.l[l].filmb + r] += 1.f;
	w[lo.total - 1] = 1.f;
	for (auto& v : audio) v = 0.5f * U(rng);
	for (auto& v : knobs) v = 0.5f + 0.5f * U(rng);
	for (auto& v : tgt) v = 0.3f * U(rng);
	auto lossFn = [&](const float* yy, float* dy) { double s = 0; for (size_t t = 0; t < T; t++) { float d = yy[t] - tgt[t]; s += d * d; dy[t] = 2.f * d / T; } return s / T; };
	auto bench = [&](const char* name, pnam::Tier& tier) {
		tier.step(w.data(), audio.data(), knobs.data(), lossFn, g.data(), y.data());
		const int n = 3; double best = 1e9;
		for (int i = 0; i < n; i++) {
			std::fill(g.begin(), g.end(), 0.f);
			auto t0 = std::chrono::steady_clock::now();
			tier.step(w.data(), audio.data(), knobs.data(), lossFn, g.data(), y.data());
			double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			if (s < best) best = s;
		}
		std::printf("%-6s best step time (T=%zu): %.1f ms\n", name, T, best * 1e3);
	};
	auto cpu = pnam::makeTier(lo, T);
	bench("CPU", *cpu);
	auto gpu = pnam::gpu::makeGpuTier(lo, T);
	bench("GPU", *gpu);
	// batched: 16 examples in one call, reported per example
	const long B = 16;
	auto gpuB = pnam::gpu::makeGpuTier(lo, T, B);
	std::vector<float> audioB(B * T), knobsB(B * lo.P), gB(lo.total);
	for (auto& v : audioB) v = 0.5f * U(rng);
	for (auto& v : knobsB) v = 0.5f + 0.5f * U(rng);
	auto lossB = [&](long e, const float* yy, float* dy) { double s = 0; for (size_t t = 0; t < T; t++) { float d = yy[t] - tgt[t]; s += d * d; dy[t] = 2.f * d / T; } return s / T + 0 * e; };
	gpuB->stepBatch(B, w.data(), audioB.data(), knobsB.data(), lo.P, lossB, gB.data());
	double bestB = 1e9;
	for (int i = 0; i < 3; i++) {
		std::fill(gB.begin(), gB.end(), 0.f);
		auto t0 = std::chrono::steady_clock::now();
		gpuB->stepBatch(B, w.data(), audioB.data(), knobsB.data(), lo.P, lossB, gB.data());
		double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		bestB = std::min(bestB, s);
	}
	{
		std::vector<float> yv(T);
		gpu->forward(w.data(), audio.data(), knobs.data(), yv.data());
		double bf = 1e9;
		for (int i = 0; i < 3; i++) {
			auto t0 = std::chrono::steady_clock::now();
			gpu->forward(w.data(), audio.data(), knobs.data(), yv.data());
			bf = std::min(bf, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		}
		std::printf("GPU forward only (B=1): %.1f ms\n", bf * 1e3);
	}
	std::printf("GPU batched B=%ld best per example: %.1f ms (batch %.1f ms)\n", B, bestB * 1e3 / B, bestB * 1e3);
}
