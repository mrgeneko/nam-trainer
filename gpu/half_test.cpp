// Half-precision GPU training steps (Engine with gpuHalf) against float32 GPU steps, on the same batch: even widths keep
// half-precision activations and must stay within the tolerances measured in docs/vulkan-mlp-film-plan.md (round 8); an
// odd width runs float32 and must be identical; validation is float32 either way.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "engine.h"
#include "model.h"

using namespace pnam;

int main() {
	const std::vector<Layout> los = {Layout(4, 8, 8), Layout(5, 8, 8), Layout(8, 8, 8), Layout(16, 8, 16)};
	const int NT = static_cast<int>(los.size()), P = los[0].P;
	std::mt19937 rng(21);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::normal_distribution<float> G(0.f, 1.f);
	std::vector<std::vector<float>> w(NT);
	for (int i = 0; i < NT; i++) {
		const Layout& lo = los[i];
		w[i].resize(lo.total);
		for (auto& v : w[i]) v = 0.08f * U(rng);
		for (int l = 0; l < NL; l++)
			for (int r = 0; r < lo.C; r++) w[i][lo.l[l].filmb + r] += 1.f;
		w[i][lo.total - 1] = 1.f;
	}
	const long lead = historyLength(), T = 4000, B = 8;
	Batch b;
	b.B = B;
	b.T = T;
	b.lead = lead;
	b.audio.resize(static_cast<size_t>(B) * (lead + T));
	b.target.resize(static_cast<size_t>(B) * T);
	b.knobs.resize(static_cast<size_t>(B) * P);
	for (auto& v : b.audio) v = 0.5f * U(rng);
	for (auto& v : b.knobs) v = 0.5f + 0.5f * U(rng);
	// a target with a plausible residual: the float32 engine's own output plus noise
	LossConfig cfg;
	Engine f32(los, 4, true, false);
	std::vector<float> y;
	f32.forward(2, w[2], b, y);
	for (long e = 0; e < B; e++)
		for (long t = 0; t < T; t++) b.target[e * T + t] = y[e * T + t] + 0.05f * G(rng);

	std::vector<std::vector<float>> g32, g16;
	const double l32 = f32.step(w, b, cfg, g32);
	const EvalResult e32 = f32.evaluate(w, b, cfg);
	Engine f16(los, 4, true, true);
	const double l16 = f16.step(w, b, cfg, g16);
	const EvalResult e16 = f16.evaluate(w, b, cfg);

	bool ok = true;
	auto check = [&](const char* what, int tier, double v, double tol) {
		const bool pass = v <= tol;
		std::printf("width %2d  %-34s %.3e (limit %.0e)  %s\n", los[tier].C, what, v, tol, pass ? "OK" : "FAIL");
		ok = ok && pass;
	};
	std::printf("step loss fp32 %.8g fp16 %.8g\n", l32, l16);
	for (int i = 0; i < NT; i++) {
		double dn = 0, gn = 0, dot = 0, hn = 0;
		for (size_t k = 0; k < g32[i].size(); k++) {
			dn += double(g32[i][k] - g16[i][k]) * (g32[i][k] - g16[i][k]);
			gn += double(g32[i][k]) * g32[i][k];
			hn += double(g16[i][k]) * g16[i][k];
			dot += double(g32[i][k]) * g16[i][k];
		}
		const bool odd = los[i].C % 2 != 0;
		check("gradient rel L2 error", i, std::sqrt(dn / gn), odd ? 0.0 : 0.15);
		check("gradient 1 - cosine", i, 1 - dot / std::sqrt(gn * hn), odd ? 0.0 : 1e-3);
		check("validation loss (rel, fp32 both)", i, std::fabs(e16.loss[i] - e32.loss[i]) / e32.loss[i], 0.0);
	}
	check("summed step loss (rel)", 2, std::fabs(l16 - l32) / l32, 0.02);
	std::printf(ok ? "PASSED\n" : "FAILED\n");
	return ok ? 0 : 1;
}
