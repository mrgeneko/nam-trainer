// Parity test: skip head (forward, gradient into the skip accumulator, weight/bias/scale gradients).
// The reference transcribes the CPU code in tier_interleaved.inc runForward/runBackward (the head lives inside the
// tier class, so it is not callable from here). HK = 16 and C = 8, as in model.h.
// Usage: head_test head_fwd.spv head_bwd_dskip.spv head_bwd_reduce.spv
#include <cmath>
#include <random>
#include <vector>

#include "vk_util.h"

constexpr uint32_t C = 8, HK = 16;
struct P5 { uint32_t T, C, HK; float hbias, headScale; };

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

int main(int argc, char** argv) {
	if (argc < 4) {
		std::fprintf(stderr, "usage: %s head_fwd.spv head_bwd_dskip.spv head_bwd_reduce.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pf = vku::makePipe(c, argv[1], 4, sizeof(P5));
	vku::Pipe pd = vku::makePipe(c, argv[2], 3, sizeof(P5));
	vku::Pipe pr = vku::makePipe(c, argv[3], 6, sizeof(P5));

	std::mt19937 rng(2024);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	for (uint32_t T : {1u, 100u, 4096u}) {
		const size_t rows = T + HK - 1;
		std::vector<float> skip(rows * C), hw(HK * C), dy(T), gh0(HK * C), gb0(1), gs0(1);
		for (size_t r = 0; r < HK - 1; r++)
			for (uint32_t c2 = 0; c2 < C; c2++) skip[r * C + c2] = 0.f; // the causal zero rows
		for (size_t r = HK - 1; r < rows; r++)
			for (uint32_t c2 = 0; c2 < C; c2++) skip[r * C + c2] = U(rng);
		for (auto& v : hw) v = U(rng) * 0.2f;
		for (auto& v : dy) v = U(rng);
		for (auto& v : gh0) v = 0.1f * U(rng);
		gb0[0] = 0.1f * U(rng);
		gs0[0] = 0.1f * U(rng);
		const float hbias = 0.25f, hs = 0.8f;
		const P5 pc{T, C, HK, hbias, hs};

		// ---- forward (runForward): yRaw[t] = hbias + sum_k sum_c hw[k*C+c]*skip[t*C+k*C+c]; yOut = yRaw*hs ----
		std::vector<float> yRawR(T), yOutR(T);
		for (uint32_t t = 0; t < T; t++) {
			float acc[C] = {0};
			for (uint32_t k = 0; k < HK; k++)
				for (uint32_t cc = 0; cc < C; cc++) acc[cc] += hw[k * C + cc] * skip[(t + k) * C + cc];
			float p = hbias;
			for (uint32_t cc = 0; cc < C; cc++) p += acc[cc];
			yRawR[t] = p;
			yOutR[t] = p * hs;
		}
		vku::Buf bsk = F(c, skip), bhw = F(c, hw), byr = vku::makeBuf(c, T * 4), byo = vku::makeBuf(c, T * 4);
		vku::dispatch(c, pf, {&bsk, &bhw, &byr, &byo}, &pc, sizeof pc, (T + 63) / 64);
		const double eF = std::fmax(maxDiff(yRawR, R(c, byr, T)), maxDiff(yOutR, R(c, byo, T)));
		const double mF = maxAbs(yRawR);

		// ---- backward (runBackward head part): gscale += dy*yRaw; dyS = dy*hs; dskip scatter; ghw, ghbias ----
		std::vector<float> dyS(T), dskipR(rows * C, 0.f), ghwR = gh0;
		double gscR = gs0[0], ghbR = gb0[0];
		for (uint32_t t = 0; t < T; t++) {
			gscR += dy[t] * yRawR[t];
			dyS[t] = dy[t] * hs;
		}
		for (uint32_t t = 0; t < T; t++) ghbR += dyS[t];
		// dskip[(t+k)*C+c] += hw[k*C+c] * dyS[t]   (the CPU scatter)
		for (uint32_t t = 0; t < T; t++)
			for (uint32_t k = 0; k < HK; k++)
				for (uint32_t cc = 0; cc < C; cc++) dskipR[(t + k) * C + cc] += hw[k * C + cc] * dyS[t];
		// ghw[k*C+c] += sum_t skip[(t+k)*C+c] * dyS[t]
		for (uint32_t t = 0; t < T; t++)
			for (uint32_t k = 0; k < HK; k++)
				for (uint32_t cc = 0; cc < C; cc++) ghwR[k * C + cc] += skip[(t + k) * C + cc] * dyS[t];

		vku::Buf bdy = F(c, dy), bdsk = vku::makeBuf(c, rows * C * 4), bgh = F(c, gh0), bgb = F(c, gb0), bgs = F(c, gs0);
		vku::dispatch(c, pd, {&bdy, &bhw, &bdsk}, &pc, sizeof pc, (uint32_t)((rows * C + 63) / 64));
		vku::dispatch(c, pr, {&bsk, &bdy, &byr, &bgh, &bgb, &bgs}, &pc, sizeof pc, HK * C + 2);
		const double eB = std::fmax(maxDiff(dskipR, R(c, bdsk, rows * C)),
		                  std::fmax(maxDiff(ghwR, R(c, bgh, HK * C)),
		                  std::fmax(std::fabs(ghbR - R(c, bgb, 1)[0]), std::fabs(gscR - R(c, bgs, 1)[0]))));
		const double mB = std::fmax(maxAbs(dskipR), maxAbs(ghwR));

		const double tol = 1e-4;
		const bool ok = eF <= tol * std::fmax(1.0, mF) && eB <= tol * std::fmax(1.0, mB);
		if (!ok) failures++;
		std::printf("T=%5u  fwd max|err|=%.2e  bwd max|err|=%.2e  %s\n", T, eF, eB, ok ? "OK" : "FAIL");
		for (vku::Buf* b : {&bsk, &bhw, &byr, &byo, &bdy, &bdsk, &bgh, &bgb, &bgs}) vku::destroy(c, *b);
	}
	vku::destroyPipe(c, pf);
	vku::destroyPipe(c, pd);
	vku::destroyPipe(c, pr);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
