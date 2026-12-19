// SPDX-License-Identifier: MIT
#include "guard.h"

#include <algorithm>
#include <cmath>

namespace pnam {

std::vector<int> DivergenceGuard::diverged(const std::vector<double>& esr, const std::vector<double>& best) const {
	std::vector<int> out;
	if (!enabled()) return out;
	for (size_t i = 0; i < esr.size(); i++)
		if (!std::isfinite(esr[i]) || (std::isfinite(best[i]) && esr[i] > factor * best[i]))
			out.push_back(static_cast<int>(i));
	return out;
}

bool DivergenceGuard::healthy(const std::vector<double>& esr, const std::vector<double>& best) const {
	for (size_t i = 0; i < esr.size(); i++)
		if (!std::isfinite(esr[i]) || (std::isfinite(best[i]) && !(esr[i] <= HEALTHY_RATIO * best[i]))) return false;
	return true;
}

bool DivergenceGuard::wantSnapshot(long epoch, const std::vector<double>& esr, const std::vector<double>& best,
                                   bool extraHealthy) {
	if (!enabled() || !extraHealthy || !healthy(esr, best)) return false;
	if (snapEpoch >= 0 && epoch - snapEpoch < every) return false;
	snapEpoch = epoch;
	return true;
}

bool DivergenceGuard::shouldRollback(const std::vector<double>& esr, const std::vector<double>& best,
                                     std::vector<int>& bad, const std::vector<int>& extra, bool immediate,
                                     bool spikeBad) {
	bad = diverged(esr, best);
	for (int t : extra)
		if (std::find(bad.begin(), bad.end(), t) == bad.end()) bad.push_back(t);
	if (bad.empty() && !spikeBad) {
		badStreak = 0;
		return false;
	}
	cleanEpochs = 0;
	healthyRun = 0;
	badStreak++;
	if (immediate) return true;
	for (int i : bad)
		if (!std::isfinite(esr[i])) return true;
	return badStreak >= patience;
}

bool DivergenceGuard::recoverLr() {
	if (!enabled() || recoverAfter <= 0 || cuts <= 0) return false;
	if (++cleanEpochs < recoverAfter) return false;
	cuts--;
	cleanEpochs = 0;
	return true;
}

void DivergenceGuard::calmEpoch() {
	if (resetAfter > 0 && recent > 0 && ++healthyRun >= resetAfter) recent = healthyRun = 0;
}

void DivergenceGuard::rolledBack() {
	rollbacks++;
	recent++;
	healthyRun = 0;
	cuts++;
	badStreak = cleanEpochs = 0;
}

} // namespace pnam
