// SPDX-License-Identifier: MIT
// Forward and hand-written backward. Time is processed in chunks so that only the layer inputs and the
// pre-activations are kept for a whole segment. This file is compiled with -ffast-math.
#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "profile.h"


// Channel-major kernels win on x86 (Intel AVX2 about 13%, AVX-512 about 6%); on NEON and Zen 5 AVX2 the interleaved
// kernels are faster. Force either with -DPNAM_PLANAR=1 or 0.
#ifndef PNAM_PLANAR
#if defined(__x86_64__) || defined(_M_X64)
#define PNAM_PLANAR 1
#else
#define PNAM_PLANAR 0
#endif
#endif
#if PNAM_PLANAR
#include "kernp.h"
#else
#include "kern.h"
#endif

namespace pnam {

int historyLength() {
	int n = HEAD_KERNEL - 1;
	for (int i = 0; i < NL; i++) n += (KERNEL[i] - 1) * DILATION[i];
	return n;
}

Layout::Layout(int channels, int numParams, int condHidden, float gammaB, float betaB, float actB)
    : C(channels), P(numParams), H(numParams > 0 ? condHidden : 0), D(numParams + H), gammaBound(gammaB),
      betaBound(betaB), actBound(actB) {
	size_t o = 0;
	auto take = [&](size_t n) { size_t r = o; o += n; return r; };
	if (H) {
		enc1 = take(static_cast<size_t>(H) * P);
		enc1b = take(H);
		enc2 = take(static_cast<size_t>(H) * H);
		enc2b = take(H);
	}
	rech = take(C);
	for (int i = 0; i < NL; i++) {
		l[i].conv = take(static_cast<size_t>(C) * C * KERNEL[i]);
		l[i].convb = take(C);
		l[i].mix = take(C);
		l[i].l1 = take(static_cast<size_t>(C) * C);
		l[i].l1b = take(C);
		l[i].film = take(static_cast<size_t>(2) * C * D);
		l[i].filmb = take(2 * C);
	}
	head = take(static_cast<size_t>(HEAD_KERNEL) * C);
	take(1); // head bias
	take(1); // head_scale
	total = o;
}

std::vector<std::pair<size_t, size_t>> Layout::tensors() const {
	std::vector<std::pair<size_t, size_t>> t;
	auto add = [&](size_t off, size_t n) { t.emplace_back(off, n); };
	if (H) {
		add(enc1, static_cast<size_t>(H) * P);
		add(enc1b, H);
		add(enc2, static_cast<size_t>(H) * H);
		add(enc2b, H);
	}
	add(rech, C);
	for (int i = 0; i < NL; i++) {
		add(l[i].conv, static_cast<size_t>(C) * C * KERNEL[i]);
		add(l[i].convb, C);
		add(l[i].mix, C);
		add(l[i].l1, static_cast<size_t>(C) * C);
		add(l[i].l1b, C);
		add(l[i].film, static_cast<size_t>(2) * C * D);
		add(l[i].filmb, 2 * C);
	}
	add(head, static_cast<size_t>(HEAD_KERNEL) * C);
	add(head + static_cast<size_t>(HEAD_KERNEL) * C, 1);
	add(total - 1, 1);
	return t;
}

std::vector<char> Layout::filmMask() const {
	std::vector<char> m(total, 0);
	for (size_t k = 0; k < rech; k++) m[k] = 1; // the encoder
	for (int i = 0; i < NL; i++)
		for (size_t k = l[i].film; k < l[i].filmb + 2 * C; k++) m[k] = 1;
	return m;
}

std::vector<char> Layout::trainableMask() const {
	std::vector<char> m(total, 1);
	for (size_t k = l[NL - 1].l1; k < l[NL - 1].film; k++) m[k] = 0;
	if (freezeHeadScale) m[total - 1] = 0;
	return m;
}

namespace {

constexpr long CHUNK = 1024;
constexpr float SLOPE = 0.01f;

// FiLM soft bounds, as in param_train.py FiLM.gamma_beta. Each returns the bounded value and its derivative with
// respect to the raw Linear output (the factor the weight gradients need). A bound of 0 is the identity.
inline void boundGamma(float G, float raw, float& g, float& d) {
	if (G > 0.f) {
		const float t = std::tanh((raw - 1.f) / G);
		g = 1.f + G * t;
		d = 1.f - t * t;
	} else if (G < 0.f) { // positive-only: (1+a) * sigmoid((1+a)/a * (raw-1) - log a), a = |G|
		const float a = -G;
		const float s = 1.f / (1.f + std::exp(-((1.f + a) / a * (raw - 1.f) - std::log(a))));
		g = (1.f + a) * s;
		d = (1.f + a) * (1.f + a) / a * s * (1.f - s);
	} else {
		g = raw;
		d = 1.f;
	}
}

inline void boundBeta(float B, float raw, float& b, float& d) {
	if (B > 0.f) {
		const float t = std::tanh(raw / B);
		b = B * t;
		d = 1.f - t * t;
	} else {
		b = raw;
		d = 1.f;
	}
}

#if PNAM_PLANAR
#include "tier_planar.inc"
#else
#include "tier_interleaved.inc"
#endif

} // namespace

std::unique_ptr<Tier> makeTier(const Layout& lo, size_t T) {
	auto make = [&]<int C>() -> std::unique_ptr<Tier> {
		if (lo.C == C) return std::make_unique<TierImpl<C, false>>(lo, T);
		return std::make_unique<TierImpl<C, true>>(lo, T);
	};
	if (lo.C < 1 || lo.C > MAX_CHANNELS)
		throw std::runtime_error("channel width " + std::to_string(lo.C) + " is not built (1 to 32)");
	if (lo.C <= 4) return make.template operator()<4>();
	if (lo.C <= 8) return make.template operator()<8>();
	if (lo.C <= 16) return make.template operator()<16>();
	return make.template operator()<32>();
}

} // namespace pnam
