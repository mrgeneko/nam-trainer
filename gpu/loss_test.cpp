// Parity test: the loss on the GPU (ESR with pre-emphasis, plus MRSTFT at three resolutions, with the gradient)
// against the trainer's own LossWork (src/loss.cpp, PFFFT). Calls the CPU code directly; no transcription.
// Usage: loss_test esr.spv mrstft.spv mrstft_fold.spv
#include <cmath>
#include <random>
#include <vector>

#include "loss.h"
#include "vk_util.h"

using pnam::LossConfig;
using pnam::LossWork;
using pnam::Target;

static const int FFTN[3] = {512, 1024, 2048};
static const int HOPN[3] = {128, 256, 512};

struct PE { uint32_t T, B, s; float c; };
struct PM { uint32_t T, B, F, N, HOP, H, mode, logN; float wgt; };
struct PF { uint32_t T, B, F, N, HOP, H; };

static vku::Buf F(const vku::Ctx& c, const std::vector<float>& v) {
	vku::Buf b = vku::makeBuf(c, v.size() * 4 + 4);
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
		std::fprintf(stderr, "usage: %s esr.spv mrstft.spv mrstft_fold.spv\n", argv[0]);
		return 2;
	}
	vku::Ctx c;
	vku::init(c);
	vku::Pipe pe = vku::makePipe(c, argv[1], 5, sizeof(PE));
	vku::Pipe pm = vku::makePipe(c, argv[2], 5, sizeof(PM));
	vku::Pipe pf = vku::makePipe(c, argv[3], 2, sizeof(PF));

	LossConfig cfg;  // defaults: ESR, pre-emphasis 0.85, floor 0.05, MRSTFT weight 0.1
	std::mt19937 rng(31337);
	std::uniform_real_distribution<float> U(-1.f, 1.f);
	int failures = 0;
	for (uint32_t T : {4410u, 9000u}) {
		const uint32_t B = 2;
		const size_t nT = static_cast<size_t>(B) * T;
		std::vector<float> y(nT), tgt(nT);
		for (auto& v : tgt) v = 0.3f * U(rng);
		for (size_t i = 0; i < nT; i++) y[i] = tgt[i] * 0.8f + 0.05f * U(rng);

		// ---- CPU reference ----
		std::vector<Target> tg(B);
		LossWork work;
		double meanE = 0;
		for (uint32_t b = 0; b < B; b++) {
			work.prepare(cfg, tgt.data() + b * T, T, tg[b]);
			meanE += tg[b].energy / B;
		}
		std::vector<float> gradCpu(nT, 0.f);
		double lossCpu = 0;
		for (uint32_t b = 0; b < B; b++) {
			std::vector<float> g(T);
			lossCpu += work.eval(cfg, y.data() + b * T, T, tg[b], meanE, B, g.data());
			for (uint32_t i = 0; i < T; i++) gradCpu[b * T + i] = g[i];
		}

		// ---- GPU: ESR ----
		const uint32_t s = cfg.preEmph > 0 ? 1 : 0;
		const float cpe = cfg.preEmph > 0 ? cfg.preEmph : 0.f;
		std::vector<float> pre(static_cast<size_t>(B) * (T - s)), den(B);
		for (uint32_t b = 0; b < B; b++) {
			for (uint32_t j = 0; j < T - s; j++) pre[b * (T - s) + j] = tg[b].pre[j];
			den[b] = static_cast<float>(std::max(tg[b].energy, static_cast<double>(cfg.floor) * meanE + 1e-12));
		}
		vku::Buf by = F(c, y), bpre = F(c, pre), bden = F(c, den), bnum = vku::makeBuf(c, B * 4), bgrad = vku::makeBuf(c, nT * 4);
		PE pep{T, B, s, cpe};
		vku::dispatch(c, pe, {&by, &bpre, &bden, &bnum, &bgrad}, &pep, sizeof pep, B);
		const auto numG = R(c, bnum, B);
		double esrGpu = 0;
		for (uint32_t b = 0; b < B; b++) esrGpu += numG[b] / den[b] / B;

		// ---- GPU: MRSTFT ----
		vku::Buf btgt = F(c, tgt), bdummy = F(c, std::vector<float>(1, 0.f));
		double mrGpu = 0;
		for (int r = 0; r < pnam::NRES; r++) {
			const uint32_t N = FFTN[r], HOP = HOPN[r], H = N / 2, F_ = 1 + T / HOP;
			int logN = 0;
			while ((1u << logN) < N) logN++;
			const size_t magLen = static_cast<size_t>(B) * F_ * (H + 1);
			const size_t foutLen = static_cast<size_t>(B) * F_ * N;
			// target magnitudes on the GPU (mode 0), checked against the CPU's tg.mag
			vku::Buf btmag = vku::makeBuf(c, magLen * 4), bunused = vku::makeBuf(c, 4);
			PM pm0{T, B, F_, N, HOP, H, 0, static_cast<uint32_t>(logN), 0.f};
			vku::dispatch(c, pm, {&btgt, &bdummy, &btmag, &bunused, &bunused}, &pm0, sizeof pm0, B * F_);
			std::vector<float> tmagG = R(c, btmag, magLen), tmagCpu;
			for (uint32_t b = 0; b < B; b++) tmagCpu.insert(tmagCpu.end(), tg[b].mag[r].begin(), tg[b].mag[r].end());
			const double eMag = maxDiff(tmagCpu, tmagG);
			const double mMag = maxAbs(tmagCpu);
			// gradient pass on the prediction, against the CPU target magnitudes
			vku::Buf bfout = vku::makeBuf(c, foutLen * 4), bl1 = vku::makeBuf(c, static_cast<size_t>(B) * F_ * 4);
			const double wgtD = static_cast<double>(cfg.mrstftWeight) / (static_cast<double>(pnam::NRES) * B * (H + 1) * F_);
			PM pm1{T, B, F_, N, HOP, H, 1, static_cast<uint32_t>(logN), static_cast<float>(wgtD)};
			vku::Buf by2 = F(c, y);
			vku::Buf btm = F(c, tmagCpu);
			vku::dispatch(c, pm, {&by2, &btm, &bunused, &bfout, &bl1}, &pm1, sizeof pm1, B * F_);
			const auto l1G = R(c, bl1, static_cast<size_t>(B) * F_);
			for (uint32_t b = 0; b < B; b++) {
				double acc = 0;
				for (uint32_t f = 0; f < F_; f++) acc += l1G[b * F_ + f];
				mrGpu += acc * wgtD;
			}
			// fold the frame gradients into the gradient buffer
			PF pf1{T, B, F_, N, HOP, H};
			vku::dispatch(c, pf, {&bfout, &bgrad}, &pf1, sizeof pf1, (B * T + 255) / 256);
			vku::destroy(c, btmag);
			vku::destroy(c, bunused);
			vku::destroy(c, bfout);
			vku::destroy(c, bl1);
			vku::destroy(c, by2);
			vku::destroy(c, btm);
			std::printf("  T=%u N=%u: target magnitudes max|err|=%.2e (|mag| max %.2f)\n", T, N, eMag, mMag);
			if (eMag > 1e-4 * std::fmax(1.0, mMag)) failures++;
		}
		const auto gradG = R(c, bgrad, nT);
		const double lossGpu = esrGpu + mrGpu;
		const double eL = std::fabs(lossGpu - lossCpu) / std::fmax(1e-12, std::fabs(lossCpu));
		const double eG = maxDiff(gradCpu, gradG);
		const double mG = maxAbs(gradCpu);
		const bool ok = eL < 1e-4 && eG <= 1e-4 * std::fmax(1.0, mG);
		if (!ok) failures++;
		std::printf("T=%5u  loss cpu=%.6f gpu=%.6f (rel %.1e)  grad max|err|=%.2e (|grad| max %.2e)  %s\n", T, lossCpu,
		            lossGpu, eL, eG, mG, ok ? "OK" : "FAIL");
		for (vku::Buf* b : {&by, &bpre, &bden, &bnum, &bgrad, &btgt, &bdummy}) vku::destroy(c, *b);
	}
	vku::destroyPipe(c, pe);
	vku::destroyPipe(c, pm);
	vku::destroyPipe(c, pf);
	vku::shutdown(c);
	std::printf("%s\n", failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
