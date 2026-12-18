// Wall-clock time of whole training steps and validation passes through the Engine, as the trainer runs them.
// Usage: [HALF=1] PNAM_GPU_SHADERS=<folder with the .spv files> engine_bench [widths=4,6,8] [B=16] [T=44100] [cpu]
// Prints the best and median of 10 steps after 3 warm-up steps, and the best of 3 validation passes (B = 64).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "engine.h"
#include "model.h"

using namespace pnam;

int main(int argc, char** argv) {
	std::vector<int> widths = {4, 6, 8};
	if (argc > 1) {
		widths.clear();
		std::stringstream ss(argv[1]);
		for (std::string s; std::getline(ss, s, ',');) widths.push_back(std::atoi(s.c_str()));
	}
	const int B = argc > 2 ? std::atoi(argv[2]) : 16;
	const long T = argc > 3 ? std::atol(argv[3]) : 44100;
	const bool gpu = !(argc > 4 && std::strcmp(argv[4], "cpu") == 0);
	std::vector<Layout> los;
	for (int c : widths) los.emplace_back(c, 8, 8);
	const int NT = static_cast<int>(los.size()), P = los[0].P;
	std::mt19937 rng(11);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::vector<std::vector<float>> w(NT);
	for (int i = 0; i < NT; i++) {
		const Layout& lo = los[i];
		w[i].resize(lo.total);
		for (auto& v : w[i]) v = 0.08f * U(rng);
		for (int l = 0; l < NL; l++)
			for (int r = 0; r < lo.C; r++) w[i][lo.l[l].filmb + r] += 1.f;
		w[i][lo.total - 1] = 1.f;
	}
	const long lead = historyLength();
	auto makeBatch = [&](int n) {
		Batch b;
		b.B = n;
		b.T = T;
		b.lead = lead;
		b.audio.resize(static_cast<size_t>(n) * (lead + T));
		b.target.resize(static_cast<size_t>(n) * T);
		b.knobs.resize(static_cast<size_t>(n) * P);
		for (auto& v : b.audio) v = 0.5f * U(rng);
		for (auto& v : b.target) v = 0.3f * U(rng);
		for (auto& v : b.knobs) v = 0.5f + 0.5f * U(rng);
		return b;
	};
	const Batch train = makeBatch(B), val = makeBatch(64);
	LossConfig cfg;
	Engine e(los, std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 6, gpu, std::getenv("HALF") != nullptr); // HALF=1: half-precision training steps
	std::vector<std::vector<float>> g;
	auto now = [] { return std::chrono::steady_clock::now(); };
	auto ms = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count() * 1e3; };
	// warm up for a while first (WARM seconds, default 2): the GPU's clocks need about that long under load, and a
	// short run measures them still ramping up
	const double warm = std::getenv("WARM") ? std::atof(std::getenv("WARM")) : 2.0;
	for (const auto t0 = now(); ms(t0, now()) < warm * 1e3 || false;) e.step(w, train, cfg, g);
	std::vector<double> st;
	for (int r = 0; r < 40; r++) {
		const auto t0 = now();
		e.step(w, train, cfg, g);
		st.push_back(ms(t0, now()));
	}
	std::sort(st.begin(), st.end());
	e.evaluate(w, val, cfg);
	double ev = 1e30;
	for (int r = 0; r < 3; r++) {
		const auto t0 = now();
		e.evaluate(w, val, cfg);
		ev = std::min(ev, ms(t0, now()));
	}
	// a validation right after a training step (the activation arena changes storage between them)
	double evAfter = 1e30;
	for (int r = 0; r < 3; r++) {
		e.step(w, train, cfg, g);
		const auto t0 = now();
		e.evaluate(w, val, cfg);
		evAfter = std::min(evAfter, ms(t0, now()));
	}
	std::string ws;
	for (int c : widths) ws += (ws.empty() ? "" : ",") + std::to_string(c);
	std::printf("%s widths %s B=%d T=%ld: step best %.1f ms, median %.1f ms; validation (64) best %.1f ms, after a step %.1f ms\n",
	            gpu ? "vulkan" : "cpu", ws.c_str(), B, T, st[0], st[st.size() / 2], ev, evAfter);
}
