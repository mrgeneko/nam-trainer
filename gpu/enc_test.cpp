// Parity test: knob encoder forward and backward (tier_interleaved.inc encode and encoderGrad). The reference
// transcribes those two functions; they are private to the tier class. Tested at (P, H) = (8, 8) and (5, 16).
// Usage: enc_test enc_fwd.spv enc_bwd.spv
#include <cmath>
#include <random>
#include <vector>

#include "vk_util.h"

struct PP { uint32_t P, H; };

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
static double maxAbs(const std::vector<float>& a) {
	double m = 0;
	for (float v : a) m = std::fmax(m, std::fabs(v));
	return m;
}
static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
static float silu(float x) { return x * sigmoid(x); }

int main(int argc, char** argv) {
	if (argc < 3) {
		std::fprintf(stderr, "usage: %s enc_fwd.spv enc_bwd.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pf = vku::makePipe(c, argv[1], 7, sizeof(PP));
	vku::Pipe pb = vku::makePipe(c, argv[2], 9, sizeof(PP));
	std::mt19937 rng(55);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	for (auto [P, H] : {std::pair<uint32_t, uint32_t>{8, 8}, {5, 16}}) {
		std::vector<float> knobs(P), e1(H * P), e1b(H), e2(H * H), e2b(H);
		for (auto& v : knobs) v = U(rng) * 0.5f + 0.5f;
		for (auto& v : e1) v = U(rng) * 0.5f;
		for (auto& v : e1b) v = U(rng) * 0.1f;
		for (auto& v : e2) v = U(rng) * 0.3f;
		for (auto& v : e2b) v = U(rng) * 0.1f;

		// ---- forward (encode) ----
		std::vector<float> hidR(H), condR(P + H);
		for (uint32_t i = 0; i < P; i++) condR[i] = knobs[i];
		for (uint32_t r = 0; r < H; r++) {
			float v = e1b[r];
			for (uint32_t p = 0; p < P; p++) v += e1[r * P + p] * knobs[p];
			hidR[r] = v;
		}
		for (uint32_t r = 0; r < H; r++) {
			float v = e2b[r];
			for (uint32_t k = 0; k < H; k++) v += e2[r * H + k] * silu(hidR[k]);
			condR[P + r] = std::tanh(v);
		}
		vku::Buf bk = F(c, knobs), be1 = F(c, e1), be1b = F(c, e1b), be2 = F(c, e2), be2b = F(c, e2b);
		vku::Buf bh = vku::makeBuf(c, H * 4), bc2 = vku::makeBuf(c, (P + H) * 4);
		PP pc{P, H};
		vku::dispatch(c, pf, {&bk, &be1, &be1b, &be2, &be2b, &bh, &bc2}, &pc, sizeof pc, 1);
		const auto hidG = R(c, bh, H), condG = R(c, bc2, P + H);
		const double eF = std::fmax(maxDiff(hidR, hidG), maxDiff(condR, condG));
		const double mF = maxAbs(condR);

		// ---- backward (encoderGrad), accumulating onto non-zero gradients ----
		std::vector<float> dcond(P + H);
		for (auto& v : dcond) v = U(rng);
		std::vector<float> g1(H * P), g1b(H), g2(H * H), g2b(H);
		for (auto& v : g1) v = 0.1f * U(rng);
		for (auto& v : g1b) v = 0.1f * U(rng);
		for (auto& v : g2) v = 0.1f * U(rng);
		for (auto& v : g2b) v = 0.1f * U(rng);
		std::vector<float> r1 = g1, r1b = g1b, r2 = g2, r2b = g2b;
		{
			std::vector<float> d2(H), d1(H, 0.f);
			for (uint32_t r = 0; r < H; r++) d2[r] = dcond[P + r] * (1.f - condR[P + r] * condR[P + r]);
			for (uint32_t r = 0; r < H; r++) {
				r2b[r] += d2[r];
				for (uint32_t k = 0; k < H; k++) {
					r2[r * H + k] += d2[r] * silu(hidR[k]);
					d1[k] += d2[r] * e2[r * H + k];
				}
			}
			for (uint32_t k = 0; k < H; k++) {
				const float s = sigmoid(hidR[k]);
				const float d = d1[k] * s * (1.f + hidR[k] * (1.f - s));
				r1b[k] += d;
				for (uint32_t p = 0; p < P; p++) r1[k * P + p] += d * knobs[p];
			}
		}
		vku::Buf bdc = F(c, dcond), bg1 = F(c, g1), bg1b = F(c, g1b), bg2 = F(c, g2), bg2b = F(c, g2b);
		// the backward reads the saved hidden and cond from the forward dispatch (same buffers)
		vku::dispatch(c, pb, {&bh, &bc2, &bdc, &bk, &be2, &bg1, &bg1b, &bg2, &bg2b}, &pc, sizeof pc, 1);
		const double eB = std::fmax(maxDiff(r1, R(c, bg1, H * P)), std::fmax(maxDiff(r1b, R(c, bg1b, H)),
		                  std::fmax(maxDiff(r2, R(c, bg2, H * H)), maxDiff(r2b, R(c, bg2b, H)))));
		const double mB = std::fmax(maxAbs(r1), maxAbs(r2));

		const double tol = 1e-4;
		const bool ok = eF <= tol * std::fmax(1.0, mF) && eB <= tol * std::fmax(1.0, mB);
		if (!ok) failures++;
		std::printf("P=%u H=%2u  fwd max|err|=%.2e  bwd max|err|=%.2e  %s\n", P, H, eF, eB, ok ? "OK" : "FAIL");
		for (vku::Buf* b : {&bk, &be1, &be1b, &be2, &be2b, &bh, &bc2, &bdc, &bg1, &bg1b, &bg2, &bg2b}) vku::destroy(c, *b);
	}
	vku::destroyPipe(c, pf);
	vku::destroyPipe(c, pb);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
