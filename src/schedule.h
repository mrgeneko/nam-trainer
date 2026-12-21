// SPDX-License-Identifier: MIT
// The learning-rate schedules param_train.py uses: CosineAnnealingWarmRestarts (open-ended, --epochs 0) with its
// early-restart / cycle-cap / ceiling-decay helpers, and CosineAnnealingLR (fixed --epochs).
#pragma once
#include <string>
#include <vector>

#include "optim.h"

namespace pnam {

struct Schedule {
	static constexpr double RESTART_FLOOR_MIN_RATIO = 10.0;
	bool openEnded = false;
	long t0 = 50, tMult = 2, tMax = 100;
	double gamma = 0; // > 0: ExponentialLR, lr *= gamma each epoch (a fixed --epochs run)
	long tCur = 0, tI = 50, lastEpoch = 0;
	double baseLr[2] = {0, 0};
	double lastLr[2] = {0, 0};

	// both start from the optimiser's initialLr
	void start(AdamW& opt);
	// once per epoch, after validation
	void step(AdamW& opt);
	// restart now if the rate just set is below `floor`; returns completed epochs, or 0
	long earlyRestartAtFloor(AdamW& opt, double floor);
	bool capCycle(long maxPeriod);
	// set the optimiser's rates from the position and baseLr (used on resume)
	void applyLr(AdamW& opt);
};

struct CapResult { long value = 0; std::string notice, error; };
CapResult resolveRestartMaxPeriod(bool given, long requested, long restartPeriod, long restartMult);
struct StaleResult { long cycles = 0, epochs = 0; std::string notice; };
StaleResult resolveStaleRules(bool cyclesGiven, long cycles, bool epochsGiven, long epochs, long maxPeriod);

// The relative-gain plateau rule (--plateau-gain). `best` is the best validation ESR so far after each completed epoch
// (best[0] = epoch 1), `lrFrac` the current learning rate over the initial one.
struct PlateauRule { double minGain = 0; long window = 0; long armEpoch = 0; double armLrFrac = 0.2; };
struct PlateauVerdict { bool fire = false; bool armed = false; double gain = 0; };
// window: 0 -> 12% of the planned epochs (at least 20); armEpoch: < 0 -> half the planned epochs. `planned` = 0 means an
// open-ended run, which has no planned length: it needs an explicit window and arms at once.
PlateauRule resolvePlateauRule(double minGain, long window, long armEpoch, double armLrFrac, long planned);
// Fires when the run is armed (epoch >= armEpoch and lrFrac <= armLrFrac) and the best ESR improved by less than minGain
// (a fraction of the best `window` epochs ago) over the last `window` epochs.
PlateauVerdict checkPlateau(const PlateauRule& r, const std::vector<double>& best, double lrFrac);

} // namespace pnam
