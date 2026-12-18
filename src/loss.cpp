// SPDX-License-Identifier: MIT
// This file is compiled with -ffast-math. FFT: PFFFT (see third_party/pffft).
#include <stdexcept>
#include <string>
#include "loss.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>

extern "C" {
#include "pffft.h"
}

namespace pnam {
namespace {

constexpr int FFT[NRES] = {512, 1024, 2048};
constexpr int HOP[NRES] = {128, 256, 512};
constexpr float EPS = 1e-8f;
constexpr int MAXFFT = 2048;

struct Shared {
	PFFFT_Setup* setup[NRES];
	std::vector<float> win[NRES];
	Shared() {
		for (int r = 0; r < NRES; r++) {
			setup[r] = pffft_new_setup(FFT[r], PFFFT_REAL);
			win[r].resize(FFT[r]);
			for (int n = 0; n < FFT[r]; n++)
				win[r][n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * n / FFT[r]));
		}
	}
};
const Shared& shared() {
	static Shared s;
	return s;
}

long frames(int r, long T) { return 1 + T / HOP[r]; }

} // namespace

LossWork::LossWork() {
	in_ = static_cast<float*>(pffft_aligned_malloc(MAXFFT * sizeof(float)));
	spec_ = static_cast<float*>(pffft_aligned_malloc(MAXFFT * sizeof(float)));
	work_ = static_cast<float*>(pffft_aligned_malloc(MAXFFT * sizeof(float)));
	if (!in_ || !spec_ || !work_) throw std::bad_alloc();
}
LossWork::~LossWork() {
	pffft_aligned_free(in_);
	pffft_aligned_free(spec_);
	pffft_aligned_free(work_);
}

void LossWork::reflectPad(const float* x, long T, long p) {
	if (p >= T) throw std::runtime_error("loss: the spectral loss needs more than " + std::to_string(p) + " samples per example (got " + std::to_string(T) + ")");
	pad_.resize(T + 2 * p);
	for (long i = 0; i < p; i++) {
		pad_[i] = x[p - i];
		pad_[p + T + i] = x[T - 2 - i];
	}
	std::memcpy(pad_.data() + p, x, T * sizeof(float));
}

// leaves the ordered spectrum [re0, reN/2, re1, im1, ...] of frame f in spec_
void LossWork::frame(int r, long f) {
	const int N = FFT[r];
	const float* s = pad_.data() + f * HOP[r];
	const float* w = shared().win[r].data();
	for (int n = 0; n < N; n++) in_[n] = s[n] * w[n];
	pffft_transform_ordered(shared().setup[r], in_, spec_, work_, PFFFT_FORWARD);
}

void LossWork::prepare(const LossConfig& cfg, const float* t, long T, Target& out) {
	out.raw.assign(t, t + T);
	double raw = 0;
	for (long i = 0; i < T; i++) raw += static_cast<double>(t[i]) * t[i];
	out.rawEnergy = raw;
	const float c = cfg.preEmph > 0 ? cfg.preEmph : 0.f;
	const long skip = cfg.preEmph > 0 ? 1 : 0;
	out.pre.resize(T - skip);
	double e = 0;
	for (long i = 0; i + skip < T; i++) {
		const float v = t[i + skip] - c * t[i];
		out.pre[i] = v;
		e += static_cast<double>(v) * v;
	}
	out.energy = e;
	for (int r = 0; r < NRES; r++) {
		const int N = FFT[r], H = N / 2;
		const long F = frames(r, T);
		out.mag[r].resize(F * (H + 1));
		reflectPad(t, T, H);
		for (long f = 0; f < F; f++) {
			frame(r, f);
			float* m = out.mag[r].data() + f * (H + 1);
			m[0] = std::sqrt(std::max(spec_[0] * spec_[0], EPS));
			m[H] = std::sqrt(std::max(spec_[1] * spec_[1], EPS));
			for (int k = 1; k < H; k++)
				m[k] = std::sqrt(std::max(spec_[2 * k] * spec_[2 * k] + spec_[2 * k + 1] * spec_[2 * k + 1], EPS));
		}
	}
}

double LossWork::eval(const LossConfig& cfg, const float* y, long T, const Target& tg, double meanEnergy, int B,
                      float* grad) {
	if (grad) std::memset(grad, 0, T * sizeof(float));
	double loss = 0;
	if (cfg.mse) {
		const double scale = 1.0 / (static_cast<double>(B) * T);
		double sse = 0;
		for (long i = 0; i < T; i++) {
			const float d = y[i] - tg.raw[i];
			sse += static_cast<double>(d) * d;
			if (grad) grad[i] = static_cast<float>(2.0 * scale) * d;
		}
		loss = sse * scale;
	} else {
		const double den = std::max(tg.energy, static_cast<double>(cfg.floor) * meanEnergy + 1e-12);
		const float g2 = static_cast<float>(2.0 / (den * B));
		const float c = cfg.preEmph > 0 ? cfg.preEmph : 0.f;
		const long skip = cfg.preEmph > 0 ? 1 : 0;
		double num = 0;
		for (long i = 0; i + skip < T; i++) {
			const float d = (y[i + skip] - c * y[i]) - tg.pre[i];
			num += static_cast<double>(d) * d;
			if (grad) {
				grad[i + skip] += g2 * d;
				grad[i] -= c * g2 * d;
			}
		}
		loss = num / den / B;
	}
	if (cfg.mrstftWeight == 0.f) return loss;
	for (int r = 0; r < NRES; r++) {
		const int N = FFT[r], H = N / 2;
		const long F = frames(r, T);
		const float wgt = static_cast<float>(static_cast<double>(cfg.mrstftWeight) /
		                                     (static_cast<double>(NRES) * B * (H + 1) * F));
		const float* w = shared().win[r].data();
		reflectPad(y, T, H);
		if (grad) gpad_.assign(T + 2 * H, 0.f);
		double l1 = 0;
		for (long f = 0; f < F; f++) {
			frame(r, f);
			const float* tm = tg.mag[r].data() + f * (H + 1);
			float acc = 0;
			// spec_ is overwritten with the input of the unnormalised inverse: DC and Nyquist whole, other bins halved
			for (int e = 0; e < 2; e++) {
				const int k = e ? H : 0;
				const float re = spec_[e], p = re * re, m = std::sqrt(std::max(p, EPS)), d = m - tm[k];
				acc += std::fabs(d);
				spec_[e] = p >= EPS ? wgt * static_cast<float>((d > 0) - (d < 0)) * re / m : 0.f;
			}
			for (int k = 1; k < H; k++) {
				const float re = spec_[2 * k], im = spec_[2 * k + 1], p = re * re + im * im;
				const float m = std::sqrt(std::max(p, EPS)), d = m - tm[k];
				acc += std::fabs(d);
				const float s = p >= EPS ? 0.5f * wgt * ((d > 0.f ? 1.f : 0.f) - (d < 0.f ? 1.f : 0.f)) / m : 0.f;
				spec_[2 * k] = s * re;
				spec_[2 * k + 1] = s * im;
			}
			l1 += acc;
			if (grad) {
				pffft_transform_ordered(shared().setup[r], spec_, in_, work_, PFFFT_BACKWARD);
				float* gp = gpad_.data() + f * HOP[r];
				for (int n = 0; n < N; n++) gp[n] += in_[n] * w[n];
			}
		}
		loss += l1 * wgt;
		if (grad) {
			for (long i = 0; i < T; i++) grad[i] += gpad_[H + i];
			for (long i = 0; i < H; i++) {
				grad[H - i] += gpad_[i];
				grad[T - 2 - i] += gpad_[H + T + i];
			}
		}
	}
	return loss;
}

} // namespace pnam
