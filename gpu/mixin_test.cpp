// Parity test: the 1x1 mixin (forward with bias and residual, backward input and weight gradients, bias gradient)
// against the trainer's CPU kernels in src/kern.h, called as tier_interleaved.inc calls them.
// The forward and backward input/weight kernels reuse the dilated-convolution shaders with K=1, dil=0.
// Usage: mixin_test conv_fwd.spv conv_bwd_dx.spv conv_bwd_wgrad.spv mixin_residual.spv mixin_bias_grad.spv
#include <cmath>
#include <random>
#include <vector>

#include "kern.h"
#include "vk_util.h"

using Kern8 = pnam::Kern<8>;
constexpr uint32_t C = 8;
struct Push { uint32_t n, dil, K, C; };
struct PushRes { uint32_t count; };
struct PushBias { uint32_t n, C; };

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
	if (argc < 6) {
		std::fprintf(stderr, "usage: %s conv_fwd.spv conv_bwd_dx.spv conv_bwd_wgrad.spv mixin_residual.spv mixin_bias_grad.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pfw = vku::makePipe(c, argv[1], 4, sizeof(Push));
	vku::Pipe pdx = vku::makePipe(c, argv[2], 3, sizeof(Push));
	vku::Pipe pwg = vku::makePipe(c, argv[3], 3, sizeof(Push));
	vku::Pipe pres = vku::makePipe(c, argv[4], 3, sizeof(PushRes));
	vku::Pipe pbg = vku::makePipe(c, argv[5], 2, sizeof(PushBias));

	std::mt19937 rng(99);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	for (uint32_t n : {1u, 100u, 4096u}) {
		const size_t nc = static_cast<size_t>(n) * C;
		// mixin weights as stored: l1f[j*C+i] and l1t[i*C+j] (same values, transposed layout), biases l1b
		std::vector<float> l1f(C * C), l1t(C * C), l1b(C), abuf(nc), xi(nc), ds(nc), dx(nc), gl1Init(C * C), gl1bInit(C);
		for (uint32_t j = 0; j < C; j++)
			for (uint32_t i = 0; i < C; i++) l1f[j * C + i] = l1t[i * C + j] = U(rng) * 0.3f;
		for (auto& v : l1b) v = U(rng) * 0.1f;
		for (auto& v : abuf) v = U(rng);
		for (auto& v : xi) v = U(rng);
		for (auto& v : ds) v = U(rng);
		for (auto& v : dx) v = U(rng);
		for (auto& v : gl1Init) v = U(rng) * 0.1f;
		for (auto& v : gl1bInit) v = U(rng) * 0.1f;
		const Push pc{n, 0, 1, C};
		const PushBias pb{n, C};

		// ---- forward: tmp = conv<1>(abuf, l1f, bias l1b), next = xi + tmp ----
		std::vector<float> tmpR(nc), nxR(nc);
		Kern8::template conv<1>(tmpR.data(), abuf.data(), 0, l1f.data(), l1b.data(), 0, n);
		for (size_t k = 0; k < nc; k++) nxR[k] = xi[k] + tmpR[k];
		vku::Buf bab = F(c, abuf), bl1f = F(c, l1f), bl1b = F(c, l1b), btmp = vku::makeBuf(c, nc * 4);
		vku::dispatch(c, pfw, {&bab, &bl1f, &bl1b, &btmp}, &pc, sizeof pc, (nc + 63) / 64);
		vku::Buf bxi = F(c, xi), bnx = vku::makeBuf(c, nc * 4);
		PushRes pr{static_cast<uint32_t>(nc)};
		vku::dispatch(c, pres, {&btmp, &bxi, &bnx}, &pr, sizeof pr, (nc + 63) / 64);
		const double eF = std::fmax(maxDiff(tmpR, R(c, btmp, nc)), maxDiff(nxR, R(c, bnx, nc)));
		const double mF = maxAbs(nxR);

		// ---- backward input gradient: da = conv<1>(dx, l1t, init ds) ----
		std::vector<float> daR(nc);
		Kern8::template conv<1>(daR.data(), dx.data(), 0, l1t.data(), ds.data(), 1, n);
		vku::Buf bdx = F(c, dx), bl1t = F(c, l1t), bda = F(c, ds);
		vku::dispatch(c, pdx, {&bdx, &bl1t, &bda}, &pc, sizeof pc, (nc + 63) / 64);
		const double eDx = maxDiff(daR, R(c, bda, nc));
		const double mDx = maxAbs(daR);

		// ---- weight gradient: gl1 += corr<1>(dx, abuf) ----
		std::vector<float> gl1R = gl1Init;
		Kern8::template corr<1>(gl1R.data(), dx.data(), abuf.data(), 0, n);
		vku::Buf bgl = F(c, gl1Init);
		vku::dispatch(c, pwg, {&bdx, &bab, &bgl}, &pc, sizeof pc, C * C);
		const double eG = maxDiff(gl1R, R(c, bgl, C * C));
		const double mG = maxAbs(gl1R);

		// ---- bias gradient: gl1b += sum_t dx ----
		std::vector<float> gbR = gl1bInit;
		for (uint32_t t = 0; t < n; t++)
			for (uint32_t ch = 0; ch < C; ch++) gbR[ch] += dx[t * C + ch];
		vku::Buf bgb = F(c, gl1bInit);
		vku::dispatch(c, pbg, {&bdx, &bgb}, &pb, sizeof pb, C);
		const double eB = maxDiff(gbR, R(c, bgb, C));
		const double mB = maxAbs(gbR);

		const double tol = 1e-4;
		const bool ok = eF <= tol * std::fmax(1.0, mF) && eDx <= tol * std::fmax(1.0, mDx) &&
		                eG <= tol * std::fmax(1.0, mG) && eB <= tol * std::fmax(1.0, mB);
		if (!ok) failures++;
		std::printf("n=%5u  fwd=%.2e  bwd-dx=%.2e  wgrad=%.2e  bias-grad=%.2e  %s\n", n, eF, eDx, eG, eB, ok ? "OK" : "FAIL");
		for (vku::Buf* b : {&bab, &bl1f, &bl1b, &btmp, &bxi, &bnx, &bdx, &bl1t, &bda, &bgl, &bgb}) vku::destroy(c, *b);
	}
	vku::destroyPipe(c, pfw);
	vku::destroyPipe(c, pdx);
	vku::destroyPipe(c, pwg);
	vku::destroyPipe(c, pres);
	vku::destroyPipe(c, pbg);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
