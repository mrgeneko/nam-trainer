// SPDX-License-Identifier: MIT
// param_train.DivergenceGuard's decisions (--rollback-*). The trainer holds the snapshot and the weights.
#pragma once
#include <vector>

namespace pnam {

struct DivergenceGuard {
	static constexpr double HEALTHY_RATIO = 1.5;
	double factor = 0, lrScale = 0.5;
	long every = 25, maxRollbacks = 5, patience = 1, recoverAfter = 0;
	long snapEpoch = -1, rollbacks = 0, badStreak = 0, cuts = 0, cleanEpochs = 0; // snapEpoch -1: no snapshot
	// resetAfter > 0: the budget is the rollbacks since the last `resetAfter` consecutive healthy epochs (`recent`), so a run
	// that recovers gets its budget back; 0: the budget is the run's total, as before
	long resetAfter = 0, recent = 0, healthyRun = 0;
	void calmEpoch(); // once per epoch in which nothing was bad

	bool enabled() const { return factor > 0; }
	// indices of tiers whose ESR is non-finite or above factor x their best
	std::vector<int> diverged(const std::vector<double>& esr, const std::vector<double>& best) const;
	bool healthy(const std::vector<double>& esr, const std::vector<double>& best) const;
	// true if the caller must take a snapshot now
	bool wantSnapshot(long epoch, const std::vector<double>& esr, const std::vector<double>& best, bool extraHealthy = true);
	// `bad` receives the diverged tiers (validation ESR, plus `extra`: tiers another check flagged); `immediate` (a
	// non-finite stress ESR) and a non-finite validation ESR roll back at once, `spikeBad` (too many spiked steps this
	// epoch) counts as a bad epoch with no tier named. true = roll back now
	bool shouldRollback(const std::vector<double>& esr, const std::vector<double>& best, std::vector<int>& bad,
	                    const std::vector<int>& extra = {}, bool immediate = false, bool spikeBad = false);
	// once per epoch when nothing diverged: true = multiply the learning rates by 1 / lrScale
	bool recoverLr();
	bool canRollback() const { return enabled() && snapEpoch >= 0 && used() < maxRollbacks; }
	long used() const { return resetAfter > 0 ? recent : rollbacks; }
	void rolledBack(); // caller restores the snapshot and multiplies the learning rates by lrScale
};

} // namespace pnam
