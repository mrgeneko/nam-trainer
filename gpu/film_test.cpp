// Parity test: Vulkan FiLM forward, activation recompute, and backward against the CPU scalar path of
// tier_interleaved.inc (filmAct, reAct, filmBack). The reference is a line-for-line transcription of that scalar code,
// which is what every bound (AB > 0) case runs on the CPU; the unbounded vector path computes the same formulas.
// Usage: film_test film_fwd.spv film_react.spv film_bwd.spv
#include <cmath>
#include <random>
#include <vector>

#include "vk_util.h"

constexpr uint32_t C = 8;
constexpr float SLOPE = 0.01f;

struct P3 {
	uint32_t n, C;
	float ab;
};

static vku::Buf F(const vku::Ctx& c, const std::vector<float>& v) {
	vku::Buf b = vku::makeBuf(c, v.size() * 4);
	vku::upload(c, b, v.data(), v.size());
	return b;
}
static std::vector<float> R(const vku::Ctx& c, const vku::Buf& b, size_t count) {
	std::vector<float> v(count);
	vku::download(c, b, v.data(), count);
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

int main(int argc, char** argv) {
	if (argc < 4) {
		std::fprintf(stderr, "usage: %s film_fwd.spv film_react.spv film_bwd.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pf = vku::makePipe(c, argv[1], 7, sizeof(P3));
	vku::Pipe pr = vku::makePipe(c, argv[2], 4, sizeof(P3));
	vku::Pipe pb = vku::makePipe(c, argv[3], 10, sizeof(P3));

	std::mt19937 rng(777);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	for (uint32_t n : {1u, 100u, 4096u}) {
		for (float ab : {0.f, 3.f}) {
			const size_t nc = static_cast<size_t>(n) * C;
			std::vector<float> in(n), hpre0(nc), gm(C), bt(C), mix(C), sk0(nc), da(nc);
			for (auto& v : in) v = U(rng);
			for (auto& v : hpre0) v = U(rng) * 2.f;
			for (auto& v : gm) v = 1.f + 0.5f * U(rng);
			for (auto& v : bt) v = 0.3f * U(rng);
			for (auto& v : mix) v = U(rng);
			for (auto& v : sk0) v = U(rng);
			for (auto& v : da) v = U(rng);
			const P3 pc{n, C, ab};

			// ---- forward: CPU reference = filmAct scalar tail ----
			std::vector<float> hpreR = hpre0, aR(nc), skR = sk0;
			for (uint32_t t = 0; t < n; t++)
				for (uint32_t cc = 0; cc < C; cc++) {
					const size_t k = t * C + cc;
					const float h = hpreR[k] + mix[cc] * in[t];
					hpreR[k] = h;
					float v = h * gm[cc] + bt[cc];
					if (ab > 0.f) v = ab * std::tanh(v / ab);
					v = v < 0.f ? SLOPE * v : v;
					aR[k] = v;
					skR[k] += v;
				}
			vku::Buf bin = F(c, in), bh = F(c, hpre0), bgm = F(c, gm), bbt = F(c, bt), bmx = F(c, mix);
			vku::Buf ba = vku::makeBuf(c, nc * 4), bsk = F(c, sk0);
			vku::dispatch(c, pf, {&bin, &bh, &bgm, &bbt, &bmx, &ba, &bsk}, &pc, sizeof pc, (nc + 63) / 64);
			auto hGot = R(c, bh, nc), aGot = R(c, ba, nc), skGot = R(c, bsk, nc);
			const double eF = std::fmax(maxDiff(hpreR, hGot), std::fmax(maxDiff(aR, aGot), maxDiff(skR, skGot)));
			const double mF = maxAbs(aR);

			// ---- activation recompute: CPU reference = reAct ----
			// reAct runs on the saved h (filmAct overwrote hpre with h), so use hpreR
			std::vector<float> aRe(nc);
			for (uint32_t t = 0; t < n; t++)
				for (uint32_t cc = 0; cc < C; cc++) {
					const size_t k = t * C + cc;
					float v = hpreR[k] * gm[cc] + bt[cc];
					if (ab > 0.f) v = ab * std::tanh(v / ab);
					aRe[k] = v < 0.f ? SLOPE * v : v;
				}
			vku::Buf bha = F(c, hpreR), bra = vku::makeBuf(c, nc * 4);
			vku::dispatch(c, pr, {&bha, &bgm, &bbt, &bra}, &pc, sizeof pc, (nc + 63) / 64);
			const double eR = maxDiff(aRe, R(c, bra, nc));

			// ---- backward: CPU reference = filmBack scalar tail, saved a = aR, saved h = hpreR ----
			std::vector<float> dhR(nc), dgR(C, 0.f), dbR(C, 0.f), gmR(C, 0.f), goR(C, 0.f);
			for (uint32_t t = 0; t < n; t++)
				for (uint32_t cc = 0; cc < C; cc++) {
					const size_t k = t * C + cc;
					float v = aR[k] < 0.f ? SLOPE * da[k] : da[k];
					if (ab > 0.f) {
						const float q = (aR[k] < 0.f ? aR[k] / SLOPE : aR[k]) / ab;
						v *= 1.f - q * q;
					}
					dgR[cc] += v * hpreR[k]; // saved h
					dbR[cc] += v;
					const float d = v * gm[cc];
					dhR[k] = d;
					gmR[cc] += d * in[t];
					goR[cc] += d;
				}
			// accumulate onto non-zero starting gradients, as the trainer does across chunks
			std::vector<float> dg0(C), db0(C), gm0(C), go0(C);
			for (uint32_t cc = 0; cc < C; cc++) {
				dg0[cc] = 0.1f * U(rng);
				db0[cc] = 0.1f * U(rng);
				gm0[cc] = 0.1f * U(rng);
				go0[cc] = 0.1f * U(rng);
				dgR[cc] += dg0[cc];
				dbR[cc] += db0[cc];
				gmR[cc] += gm0[cc];
				goR[cc] += go0[cc];
			}
			vku::Buf bda = F(c, da), bdh = vku::makeBuf(c, nc * 4), bdg = F(c, dg0), bdb = F(c, db0), bgx = F(c, gm0),
			         bgo = F(c, go0);
			vku::dispatch(c, pb, {&bda, &ba, &bh, &bin, &bgm, &bdh, &bdg, &bdb, &bgx, &bgo}, &pc, sizeof pc, C);
			(void)bdh;
			// bh holds h after the forward kernel (in place), matching the CPU's saved hpre.
			const double eB = std::fmax(maxDiff(dhR, R(c, bdh, nc)),
			                            std::fmax(maxDiff(dgR, R(c, bdg, C)), std::fmax(maxDiff(dbR, R(c, bdb, C)),
			                                std::fmax(maxDiff(gmR, R(c, bgx, C)), maxDiff(goR, R(c, bgo, C))))));
			const double mB = maxAbs(dhR);

			const double tol = 1e-4;
			const bool ok = eF <= tol * std::fmax(1.0, mF) && eR <= tol * std::fmax(1.0, maxAbs(aRe)) &&
			                eB <= tol * std::fmax(1.0, mB);
			if (!ok) failures++;
			std::printf("n=%5u AB=%.0f  fwd max|err|=%.2e  react=%.2e  bwd=%.2e  %s\n", n, ab, eF, eR, eB,
			            ok ? "OK" : "FAIL");

			for (vku::Buf* b : {&bin, &bh, &bgm, &bbt, &bmx, &ba, &bsk, &bha, &bra, &bda, &bdh, &bdg, &bdb, &bgx, &bgo})
				vku::destroy(c, *b);
		}
	}
	vku::destroyPipe(c, pf);
	vku::destroyPipe(c, pr);
	vku::destroyPipe(c, pb);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
