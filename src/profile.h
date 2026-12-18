// SPDX-License-Identifier: MIT
// Opt-in timing for the training step (PNAM_PROFILE=1). Off by default: a disabled Scope does nothing
// and never reads the clock. Layer times are summed over the worker threads, so compare shares of the
// total, not their absolute values against the wall-clock step.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace pnam::prof {

constexpr int MAXL = 32; // at least the model's NL (23)

enum Cat : int { FWD_CONV, FWD_FILM, FWD_MIX, BWD_CONV, BWD_FILM, BWD_MIX, NCAT };
constexpr const char* CAT_NAME[NCAT] = {"fwd conv", "fwd film", "fwd mixin", "bwd conv", "bwd film", "bwd mixin"};

enum Phase : int { STEP, ADAM, TGT, BEGIN, RUN, FIN, VBATCH, VFWD, VPREP, VLOSS, NPH };
constexpr const char* PHASE_NAME[NPH] = {"engine step (fwd+loss+bwd)", "adam", "  of it: target energy (host)", "  of it: upload (host)", "  of it: GPU run + wait", "  of it: readback (host)", "validation: cut the batch", "validation: GPU forward", "validation: wait for targets", "validation: losses and ESR"};

inline bool enabled() {
	static const bool on = std::getenv("PNAM_PROFILE") != nullptr;
	return on;
}

inline std::atomic<long long> layerNs[MAXL][NCAT];
inline std::atomic<long long> phaseNs[NPH];

struct Scope {
	std::atomic<long long>* slot;
	std::chrono::steady_clock::time_point t0;
	explicit Scope(std::atomic<long long>* s) : slot(enabled() ? s : nullptr) {
		if (slot) t0 = std::chrono::steady_clock::now();
	}
	~Scope() {
		if (slot)
			*slot += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
	}
	Scope(const Scope&) = delete;
	Scope& operator=(const Scope&) = delete;
};

inline void report() {
	long long total[NCAT] = {0}, layers = 0;
	std::fprintf(stderr, "\n=== PNAM_PROFILE: per-layer time, summed over threads ===\n");
	std::fprintf(stderr, "layer  %10s %10s %10s %10s %10s %10s\n", "fwd conv", "fwd film", "fwd mixin", "bwd conv",
	             "bwd film", "bwd mixin");
	for (int l = 0; l < MAXL; l++) {
		long long row[NCAT];
		long long sum = 0;
		for (int c = 0; c < NCAT; c++) {
			row[c] = layerNs[l][c];
			sum += row[c];
		}
		if (!sum) continue;
		layers += sum;
		std::fprintf(stderr, "%5d ", l);
		for (int c = 0; c < NCAT; c++) {
			total[c] += row[c];
			std::fprintf(stderr, " %10.3f", row[c] * 1e-9);
		}
		std::fprintf(stderr, "\n");
	}
	std::fprintf(stderr, "total");
	for (int c = 0; c < NCAT; c++) std::fprintf(stderr, " %10.3f", total[c] * 1e-9);
	std::fprintf(stderr, "\n\nshare of all layer time:\n");
	for (int c = 0; c < NCAT; c++)
		std::fprintf(stderr, "  %-10s %6.1f%%\n", CAT_NAME[c], layers ? 100.0 * total[c] / layers : 0.0);
	std::fprintf(stderr, "\nwall-clock phases (s):\n");
	for (int p = 0; p < NPH; p++) std::fprintf(stderr, "  %-28s %10.3f\n", PHASE_NAME[p], phaseNs[p] * 1e-9);
	std::fprintf(stderr, "\n");
}

struct Reporter {
	~Reporter() {
		if (enabled()) report();
	}
};
inline const Reporter reporter{}; // prints once, at exit, when PNAM_PROFILE is set

} // namespace pnam::prof
