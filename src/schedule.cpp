// SPDX-License-Identifier: MIT
#include "schedule.h"

#include <algorithm>
#include <cmath>

namespace pnam {

namespace {
constexpr double PI = 3.141592653589793;
constexpr long DEFAULT_RESTART_MAX_PERIOD = 1200;
constexpr long DEFAULT_STALE_EPOCHS = 750;
} // namespace

void Schedule::applyLr(AdamW& opt) {
	for (int k = 0; k < 2; k++) {
		opt.lr[k] = baseLr[k] * (1 + std::cos(PI * tCur / tI)) / 2;
		lastLr[k] = opt.lr[k];
	}
}

void Schedule::start(AdamW& opt) {
	tCur = 0;
	tI = t0;
	lastEpoch = 0;
	for (int k = 0; k < 2; k++) {
		baseLr[k] = opt.initialLr[k];
		opt.lr[k] = lastLr[k] = baseLr[k];
	}
}

void Schedule::step(AdamW& opt) {
	lastEpoch++;
	if (openEnded) {
		if (++tCur >= tI) {
			tCur -= tI;
			tI *= tMult;
		}
		applyLr(opt);
		return;
	}
	if (gamma > 0) {
		for (int k = 0; k < 2; k++) lastLr[k] = opt.lr[k] *= gamma;
		return;
	}
	// torch's recursive ("chainable") form of CosineAnnealingLR, eta_min 0
	const long t = lastEpoch;
	for (int k = 0; k < 2; k++) {
		if (((t - 1 - tMax) % (2 * tMax) + 2 * tMax) % (2 * tMax) == 0)
			opt.lr[k] += baseLr[k] * (1 - std::cos(PI / tMax)) / 2;
		else
			opt.lr[k] *= (1 + std::cos(PI * t / tMax)) / (1 + std::cos(PI * (t - 1) / tMax));
		lastLr[k] = opt.lr[k];
	}
}

long Schedule::earlyRestartAtFloor(AdamW& opt, double floor) {
	if (floor <= 0 || !openEnded || tCur == 0) return 0;
	if (opt.lr[0] >= floor || baseLr[0] < RESTART_FLOOR_MIN_RATIO * floor) return 0;
	const long completed = tCur;
	tCur = 0;
	tI *= tMult;
	for (int k = 0; k < 2; k++) opt.lr[k] = lastLr[k] = baseLr[k];
	return completed;
}

bool Schedule::capCycle(long maxPeriod) {
	if (maxPeriod <= 0 || !openEnded) return false;
	const long capped = std::max(tCur + 1, std::min(tI, maxPeriod));
	if (capped == tI) return false;
	tI = capped;
	return true;
}

CapResult resolveRestartMaxPeriod(bool given, long requested, long restartPeriod, long restartMult) {
	if (!given) {
		if (restartPeriod >= DEFAULT_RESTART_MAX_PERIOD)
			return {0, "--restart-period " + std::to_string(restartPeriod) +
			           " is at or above the default --restart-max-period ceiling; leaving cycle growth UNCAPPED.", ""};
		return {DEFAULT_RESTART_MAX_PERIOD, "", ""};
	}
	if (requested == 0) return {0, "", ""};
	if (requested < restartPeriod)
		return {0, "", "--restart-max-period (" + std::to_string(requested) + ") is below --restart-period (" +
		               std::to_string(restartPeriod) + "): the cap can only stop cycle growth."};
	if (restartMult == 1) return {requested, "--restart-max-period is a no-op at --restart-mult 1.", ""};
	return {requested, "", ""};
}

StaleResult resolveStaleRules(bool cyclesGiven, long cycles, bool epochsGiven, long epochs, long maxPeriod) {
	StaleResult r{cycles, epochs, ""};
	if (maxPeriod > 0) {
		if (!epochsGiven) r.epochs = DEFAULT_STALE_EPOCHS;
		if (!cyclesGiven) r.cycles = 0;
	} else {
		if (!epochsGiven) r.epochs = 0;
		if (!cyclesGiven) {
			r.cycles = 3;
			r.notice = "cycle growth is uncapped, so --stale-cycles 3 stays the plateau rule.";
		}
	}
	if (r.cycles == 0 && r.epochs == 0)
		r.notice = "both plateau rules are disabled -- this run will train until STOP or it is killed.";
	return r;
}


PlateauRule resolvePlateauRule(double minGain, long window, long armEpoch, double armLrFrac, long planned) {
	PlateauRule r;
	r.minGain = minGain;
	r.armLrFrac = armLrFrac;
	r.window = window > 0 ? window : (planned > 0 ? std::max(20L, static_cast<long>(planned * 0.12 + 0.5)) : 0);
	r.armEpoch = armEpoch >= 0 ? armEpoch : (planned > 0 ? planned / 2 : 0);
	return r;
}

PlateauVerdict checkPlateau(const PlateauRule& r, const std::vector<double>& best, double lrFrac) {
	PlateauVerdict v;
	const long n = static_cast<long>(best.size());
	if (r.minGain <= 0 || r.window <= 0 || n <= r.window) return v;
	if (n < r.armEpoch || lrFrac > r.armLrFrac) return v;
	v.armed = true;
	const double old = best[n - 1 - r.window], now = best[n - 1];
	if (!(old > 0)) return v;
	v.gain = (old - now) / old;
	v.fire = v.gain < r.minGain;
	return v;
}

} // namespace pnam
