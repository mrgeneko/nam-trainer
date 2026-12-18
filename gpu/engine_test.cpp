// Engine with Vulkan tiers against the CPU engine: step, evaluate, forward and render. Exercises the batched forward
// path (gpuForward) including chunking: the step creates batch tiers of capacity 8, which evaluate (B = 20) then
// reuses in chunks of 8.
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
static double rel(double a, double b) { return std::fabs(a - b) / std::fmax(std::fabs(b), 1e-12); }

int main() {
	const std::vector<Layout> los = {Layout(8, 8, 8), Layout(16, 8, 16)};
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
	auto makeBatch = [&](int B, long T, long lead) {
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
		return b;
	};
	const long lead = 1200, T = 2000;
	const Batch train = makeBatch(8, T, lead), val = makeBatch(20, T, lead);
	LossConfig cfg;

	Engine cpu(los, 4, false), gpu(los, 4, true);
	bool ok = true;
	auto check = [&](const char* what, double err, double tol) {
		const bool pass = err <= tol;
		std::printf("%-34s err=%.2e  %s\n", what, err, pass ? "OK" : "FAIL");
		ok = ok && pass;
	};

	std::vector<std::vector<float>> gc, gg;
	const double lc = cpu.step(w, train, cfg, gc), lg = gpu.step(w, train, cfg, gg);
	check("step loss (rel)", rel(lg, lc), 1e-5);
	for (int i = 0; i < NT; i++) check("step grad (max err / max |grad|)", maxDiff(gg[i], gc[i]) / maxAbs(gc[i]), 1e-4);

	// the loss variants and shapes of the GPU loss (stepTogetherGpuLoss) against the CPU loss: MSE, no pre-emphasis,
	// no spectral term, other weights and floor; lengths that are not multiples of the STFT hops, other batch sizes
	{
		struct V { const char* name; LossConfig c; long B, T; };
		LossConfig mse = cfg, nopre = cfg, nospec = cfg, other = cfg;
		mse.mse = true;
		nopre.preEmph = 0.f;
		nospec.mrstftWeight = 0.f;
		other.mrstftWeight = 0.4f;
		other.floor = 0.3f;
		other.preEmph = 0.5f;
		const V vs[] = {{"mse", mse, 8, 2000}, {"no pre-emphasis", nopre, 8, 2000}, {"no spectral term", nospec, 8, 2000},
		                {"weights", other, 3, 1777}, {"odd length", cfg, 5, 1531}, {"short", cfg, 2, 1030}};
		for (const V& v : vs) {
			const Batch bt = makeBatch(v.B, v.T, lead);
			std::vector<std::vector<float>> g1, g2;
			const double l1 = cpu.step(w, bt, v.c, g1), l2 = gpu.step(w, bt, v.c, g2);
			char name[96];
			std::snprintf(name, sizeof name, "%s: step loss (rel)", v.name);
			check(name, rel(l2, l1), 1e-5);
			for (int i = 0; i < NT; i++) {
				std::snprintf(name, sizeof name, "%s: grad (max err / max |grad|)", v.name);
				check(name, maxDiff(g2[i], g1[i]) / maxAbs(g1[i]), 1e-4);
			}
		}
	}

	const EvalResult ec = cpu.evaluate(w, val, cfg), eg = gpu.evaluate(w, val, cfg);
	for (int i = 0; i < NT; i++) {
		check("evaluate loss (rel)", rel(eg.loss[i], ec.loss[i]), 1e-5);
		check("evaluate esr (rel)", rel(eg.esr[i], ec.esr[i]), 1e-5);
	}

	for (int i = 0; i < NT; i++) {
		std::vector<float> oc, og;
		cpu.forward(i, w[i], val, oc);
		gpu.forward(i, w[i], val, og);
		check("forward (max err / max |y|)", maxDiff(og, oc) / maxAbs(oc), 1e-5);
	}

	// render: three blocks, the first starting before the signal
	std::vector<float> audio(2 * 32768 + 5000), knobs(P);
	for (auto& v : audio) v = 0.5f * U(rng);
	for (auto& v : knobs) v = 0.5f + 0.5f * U(rng);
	for (int i = 0; i < NT; i++) {
		const auto rc = cpu.render(i, w[i], audio, knobs), rg = gpu.render(i, w[i], audio, knobs);
		check("render (max err / max |y|)", maxDiff(rg, rc) / maxAbs(rc), 1e-5);
	}
	std::printf(ok ? "PASSED\n" : "FAILED\n");
	return ok ? 0 : 1;
}
