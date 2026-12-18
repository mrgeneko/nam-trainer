// The same step repeated on one Vulkan engine: the gradient must not change from call to call.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "engine.h"
#include "model.h"
using namespace pnam;
int main() {
	const std::vector<Layout> los = {Layout(8, 3, 8)};
	const int P = los[0].P, B = 16;
	const long lead = 1200, T = 6000;
	std::mt19937 rng(11);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::vector<std::vector<float>> w(1);
	w[0].resize(los[0].total);
	for (auto& v : w[0]) v = 0.08f * U(rng);
	for (int l = 0; l < NL; l++)
		for (int r = 0; r < los[0].C; r++) w[0][los[0].l[l].filmb + r] += 1.f;
	w[0][los[0].total - 1] = 1.f;
	Batch b;
	b.B = B; b.T = T; b.lead = lead;
	b.audio.resize(static_cast<size_t>(B) * (lead + T));
	b.target.resize(static_cast<size_t>(B) * T);
	b.knobs.resize(static_cast<size_t>(B) * P);
	for (auto& v : b.audio) v = 0.5f * U(rng);
	for (auto& v : b.target) v = 0.3f * U(rng);
	for (auto& v : b.knobs) v = 0.5f + 0.5f * U(rng);
	LossConfig cfg;
	Engine gpu(los, 4, true, false);
	std::vector<std::vector<float>> g0, g;
	gpu.step(w, b, cfg, g0);
	for (int s = 1; s < 5; s++) {
		gpu.step(w, b, cfg, g);
		double md = 0, mg = 0;
		for (size_t i = 0; i < g[0].size(); i++) { md = std::fmax(md, std::fabs(double(g[0][i]) - g0[0][i])); mg = std::fmax(mg, std::fabs(double(g0[0][i]))); }
		if (s == 1) {
			const auto t = los[0].tensors();
			for (size_t q = 0; q < t.size(); q++) {
				double d1 = 0, m1 = 0;
				for (size_t i = t[q].first; i < t[q].first + t[q].second; i++) { d1 = std::fmax(d1, std::fabs(double(g[0][i]) - g0[0][i])); m1 = std::fmax(m1, std::fabs(double(g0[0][i]))); }
				if (d1 > 1e-5 * (m1 + 1e-9)) std::printf("   tensor %zu (offset %zu size %zu) drifts %.2e (max %.2e)\n", q, t[q].first, t[q].second, d1, m1);
			}
		}
		std::printf("repeat %d: max diff from the first call's gradient %.3e (max |grad| %.3e)\n", s, md, mg);
	}
}
