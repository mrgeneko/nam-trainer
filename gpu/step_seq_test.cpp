// A training-like sequence of steps: different batches and changing weights, the Vulkan engine against the CPU engine
// at every step (loss and gradients). A single step from a fresh state (engine_test) does not show state that one step
// leaves behind for the next. Both engines get the same weights, updated with the CPU engine's gradient.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "engine.h"
#include "model.h"

using namespace pnam;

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

int main(int argc, char** argv) {
	const bool half = argc > 1 && std::string(argv[1]) == "half";
	const int B = argc > 2 ? std::atoi(argv[2]) : 16;
	const long lead = 1200, T = argc > 3 ? std::atol(argv[3]) : 6000;
	const std::vector<Layout> los = {Layout(8, 3, 8)};
	const int P = los[0].P;
	std::mt19937 rng(11);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::vector<std::vector<float>> w(1);
	{
		const Layout& lo = los[0];
		w[0].resize(lo.total);
		for (auto& v : w[0]) v = 0.08f * U(rng);
		for (int l = 0; l < NL; l++)
			for (int r = 0; r < lo.C; r++) w[0][lo.l[l].filmb + r] += 1.f;
		w[0][lo.total - 1] = 1.f;
	}
	LossConfig cfg;
	Engine cpu(los, 4, false), gpu(los, 4, true, half);
	bool ok = true;
	for (int s = 0; s < 12; s++) {
		Batch b;
		b.B = B;
		b.T = T;
		b.lead = lead;
		b.audio.resize(static_cast<size_t>(B) * (lead + T));
		b.target.resize(static_cast<size_t>(B) * T);
		b.knobs.resize(static_cast<size_t>(B) * P);
		for (auto& v : b.audio) v = 0.5f * U(rng);
		for (auto& v : b.target) v = 0.3f * U(rng);
		for (auto& v : b.knobs) v = 0.5f + 0.5f * U(rng);
		std::vector<std::vector<float>> gc, gg;
		const double lc = cpu.step(w, b, cfg, gc), lg = gpu.step(w, b, cfg, gg);
		const double e = maxDiff(gg[0], gc[0]) / maxAbs(gc[0]);
		const bool pass = std::fabs(lg - lc) / std::fmax(std::fabs(lc), 1e-12) < (half ? 2e-2 : 1e-4) && e < (half ? 1e-1 : 1e-3);
		std::printf("step %2d  loss cpu %.6f vulkan %.6f  grad err %.2e  %s\n", s, lc, lg, e, pass ? "OK" : "FAIL");
		ok = ok && pass;
		if (!pass && s == 1) { // which tensors differ
			const Layout& lo = los[0];
			const auto t = lo.tensors();
			for (size_t q = 0; q < t.size(); q++) {
				double md = 0, mg = 0;
				for (size_t i = t[q].first; i < t[q].first + t[q].second; i++) {
					md = std::fmax(md, std::fabs(static_cast<double>(gg[0][i]) - gc[0][i]));
					mg = std::fmax(mg, std::fabs(static_cast<double>(gc[0][i])));
				}
				if (md > 1e-3 * (mg + 1e-12)) std::printf("   tensor %zu (offset %zu, size %zu): err %.2e of max %.2e\n", q, t[q].first, t[q].second, md, mg);
			}
		}
		for (size_t i = 0; i < w[0].size(); i++) w[0][i] -= 0.02f * gc[0][i] / static_cast<float>(maxAbs(gc[0]));
	}
	std::printf("%s\n", ok ? "PASSED" : "FAILED");
	return ok ? 0 : 1;
}
