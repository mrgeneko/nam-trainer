// Parity test: Vulkan backward convolution (input gradient and weight gradient) against the trainer's own CPU
// kernels in src/kern.h, called the same way tier_interleaved.inc bwdLayer calls them.
// Build: see gpu/README (needs -I../src -mavx2 -mfma). Usage: bwd_conv_test conv_bwd_dx.spv conv_bwd_wgrad.spv
#include <cmath>
#include <random>
#include <vector>

#include "kern.h"
#include "vk_util.h"

using Kern8 = pnam::Kern<8>;
constexpr uint32_t C = 8;

struct Push {
	uint32_t n, dil, K, C;
};

// Reference input gradient: exactly bwdLayer's call, KN::conv<K>(dx, dh, dil, wt, dx, 1, n), with init and out kept apart.
template <int K>
static void refDx(const std::vector<float>& dh, const std::vector<float>& wt, const std::vector<float>& init, long dil,
                  long n, std::vector<float>& out) {
	out.assign(init.size(), 0.f);
	Kern8::template conv<K>(out.data(), dh.data(), dil, wt.data(), init.data(), 1, n);
}

// Reference weight gradient: exactly bwdLayer's call, KN::corr<K>(gwf, dh, x, dil, n), accumulating onto g.
template <int K>
static void refWgrad(std::vector<float>& g, const std::vector<float>& d, const std::vector<float>& x, long dil, long n) {
	Kern8::template corr<K>(g.data(), d.data(), x.data(), dil, n);
}

// Transposed weights exactly as tier_interleaved.inc builds them: wt[((K-1-k)*C+i)*C+j] = wf[(k*C+j)*C+i].
static std::vector<float> transposeW(const std::vector<float>& wf, int K) {
	std::vector<float> wt(wf.size());
	for (int i = 0; i < (int)C; i++)
		for (int j = 0; j < (int)C; j++)
			for (int k = 0; k < K; k++) wt[((K - 1 - k) * C + i) * C + j] = wf[(k * C + j) * C + i];
	return wt;
}

static double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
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
	if (argc < 3) {
		std::fprintf(stderr, "usage: %s conv_bwd_dx.spv conv_bwd_wgrad.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pdx = vku::makePipe(c, argv[1], 3, sizeof(Push));
	vku::Pipe pwg = vku::makePipe(c, argv[2], 3, sizeof(Push));

	struct Case {
		uint32_t n, dil, K;
	};
	const Case cases[] = {{1, 1, 6}, {64, 1, 6}, {1000, 3, 6}, {1000, 239, 6}, {4096, 101, 15}, {4096, 13, 15}};
	std::mt19937 rng(4321);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;

	for (const Case& cs : cases) {
		const uint32_t K = cs.K, n = cs.n, dil = cs.dil;
		const size_t padLen = static_cast<size_t>(n + (K - 1) * dil) * C; // history/lookahead
		const size_t nLen = static_cast<size_t>(n) * C;
		std::vector<float> wf(static_cast<size_t>(K) * C * C), wt, dh(padLen), init(nLen), gInit(wf.size()), d(nLen),
		    x(padLen);
		for (auto& v : wf) v = U(rng) * 0.3f;
		for (auto& v : dh) v = U(rng);
		for (auto& v : init) v = U(rng); // dx already holds earlier layers' gradient
		for (auto& v : d) v = U(rng);
		for (auto& v : x) v = U(rng);
		for (auto& v : gInit) v = U(rng); // gradients accumulate across chunks
		wt = transposeW(wf, K);
		const double refMag0 = 1.0;
		(void)refMag0;

		// ---- input gradient ----
		std::vector<float> refDxOut;
		switch (K) {
		case 6: refDx<6>(dh, wt, init, dil, n, refDxOut); break;
		case 15: refDx<15>(dh, wt, init, dil, n, refDxOut); break;
		}
		vku::Buf bdh = vku::makeBuf(c, padLen * 4), bwt = vku::makeBuf(c, wt.size() * 4), bdx = vku::makeBuf(c, nLen * 4);
		vku::upload(c, bdh, dh.data(), padLen);
		vku::upload(c, bwt, wt.data(), wt.size());
		vku::upload(c, bdx, init.data(), nLen);
		Push pc{n, dil, K, C};
		vku::dispatch(c, pdx, {&bdh, &bwt, &bdx}, &pc, sizeof pc, (n * C + 63) / 64);
		std::vector<float> gotDx(nLen);
		vku::download(c, bdx, gotDx.data(), nLen);
		const double eDx = maxAbsDiff(refDxOut, gotDx), mDx = maxAbs(refDxOut);

		// ---- weight gradient ----
		std::vector<float> refG = gInit;
		switch (K) {
		case 6: refWgrad<6>(refG, d, x, dil, n); break;
		case 15: refWgrad<15>(refG, d, x, dil, n); break;
		}
		vku::Buf bd = vku::makeBuf(c, nLen * 4), bx = vku::makeBuf(c, padLen * 4), bg = vku::makeBuf(c, wf.size() * 4);
		vku::upload(c, bd, d.data(), nLen);
		vku::upload(c, bx, x.data(), padLen);
		vku::upload(c, bg, gInit.data(), wf.size());
		vku::dispatch(c, pwg, {&bd, &bx, &bg}, &pc, sizeof pc, K * C * C);
		std::vector<float> gotG(wf.size());
		vku::download(c, bg, gotG.data(), gotG.size());
		const double eG = maxAbsDiff(refG, gotG), mG = maxAbs(refG);

		const bool ok = eDx < 1e-4 && eG < 1e-3 && mDx > 0.05 && mG > 0.05;
		if (!ok) failures++;
		std::printf("n=%5u dil=%4u K=%2u  dx: max|err|=%.3e (|ref| max %.2f)  wgrad: max|err|=%.3e (|ref| max %.2f)  %s\n",
		            n, dil, K, eDx, mDx, eG, mG, ok ? "OK" : "FAIL");
		vku::destroy(c, bdh);
		vku::destroy(c, bwt);
		vku::destroy(c, bdx);
		vku::destroy(c, bd);
		vku::destroy(c, bx);
		vku::destroy(c, bg);
	}

	vku::destroyPipe(c, pdx);
	vku::destroyPipe(c, pwg);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
