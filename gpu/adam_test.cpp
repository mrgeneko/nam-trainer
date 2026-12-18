// Parity test: AdamW update on the GPU against the trainer's own AdamW::step (src/optim.cpp) with a real tier Layout
// (channels 8, knobs 8, cond-hidden 8): real learning-rate groups and masks. Three steps, moments carried over.
// Usage: adam_test adam.spv
#include <cmath>
#include <random>
#include <vector>

#include "model.h"
#include "optim.h"
#include "vk_util.h"

using pnam::AdamW;
using pnam::Layout;

struct PA { uint32_t total; float decay0, decay1, step0, step1, sqrtBc2; };

static vku::Buf F(const vku::Ctx& c, const std::vector<float>& v) {
	vku::Buf b = vku::makeBuf(c, v.size() * 4);
	vku::upload(c, b, v.data(), v.size());
	return b;
}
static std::vector<float> R(const vku::Ctx& c, const vku::Buf& b, size_t n) {
	std::vector<float> v(n);
	vku::download(c, b, v.data(), n);
	return v;
}
static double maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
	double m = 0;
	for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs((double)a[i] - b[i]));
	return m;
}

int main(int argc, char** argv) {
	if (argc < 2) {
		std::fprintf(stderr, "usage: %s adam.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pa = vku::makePipe(c, argv[1], 5, sizeof(PA));

	Layout lo(8, 8, 8); // C=8, P=8, H=8
	const size_t total = lo.total;
	const std::vector<char> film = lo.filmMask(), live = lo.trainableMask();
	std::vector<float> kind(total);
	for (size_t p = 0; p < total; p++) kind[p] = !live[p] ? 0.f : (film[p] ? 2.f : 1.f);

	std::mt19937 rng(8);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	std::vector<float> w0(total);
	for (auto& v : w0) v = 0.2f * U(rng);

	// CPU state
	AdamW cpu;
	cpu.init({lo});
	std::vector<std::vector<float>> wC = {w0};
	// GPU state
	vku::Buf bw = F(c, w0), bm = vku::makeBuf(c, total * 4), bv = vku::makeBuf(c, total * 4), bk = F(c, kind);
	{
		std::vector<float> zero(total, 0.f);
		vku::upload(c, bm, zero.data(), total);
		vku::upload(c, bv, zero.data(), total);
	}
	cpu.lr[0] = 1e-3;
	cpu.lr[1] = 3e-3;

	int failures = 0;
	std::vector<float> wG = w0;
	for (int step = 1; step <= 3; step++) {
		std::vector<float> g(total);
		for (auto& v : g) v = U(rng) * 0.05f;
		std::vector<std::vector<float>> gC = {g};
		// CPU update
		cpu.step(wC, gC, {lo});
		// GPU update, with the same scalars the CPU computes (double, then float)
		const double bc1 = 1 - std::pow(AdamW::BETA1, cpu.steps), bc2 = 1 - std::pow(AdamW::BETA2, cpu.steps);
		float decay[2], stepSize[2];
		for (int k = 0; k < 2; k++) {
			decay[k] = static_cast<float>(1 - cpu.lr[k] * AdamW::WEIGHT_DECAY);
			stepSize[k] = static_cast<float>(-cpu.lr[k] / bc1);
		}
		PA pc{static_cast<uint32_t>(total), decay[0], decay[1], stepSize[0], stepSize[1],
		      static_cast<float>(std::sqrt(bc2))};
		vku::Buf bg = F(c, g);
		vku::dispatch(c, pa, {&bw, &bg, &bm, &bv, &bk}, &pc, sizeof pc, (total + 255) / 256);
		wG = R(c, bw, total);
		const auto mG = R(c, bm, total), vG = R(c, bv, total);
		const double eW = maxDiff(wC[0], wG), eM = maxDiff(cpu.m[0], mG), eV = maxDiff(cpu.v[0], vG);
		double mw = 0;
		for (float x : wC[0]) mw = std::fmax(mw, std::fabs(x));
		const bool ok = eW <= 1e-6 * std::fmax(1.0, mw) && eM <= 1e-6 && eV <= 1e-6;
		if (!ok) failures++;
		std::printf("step %d  w max|err|=%.2e  m=%.2e  v=%.2e  %s\n", step, eW, eM, eV, ok ? "OK" : "FAIL");
		vku::destroy(c, bg);
	}
	vku::destroy(c, bw);
	vku::destroy(c, bm);
	vku::destroy(c, bv);
	vku::destroy(c, bk);
	vku::destroyPipe(c, pa);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
