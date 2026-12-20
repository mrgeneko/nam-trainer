// SPDX-License-Identifier: MIT
// param_train's end-of-run reports: parameter sensitivity, per-combination ESR (per_combo_esr.py) and the export
// round-trip check.
#pragma once
#include <string>
#include <vector>

#include "dataset.h"
#include "engine.h"

namespace pnam {

// per knob: the largest output change when sweeping it 0..1 (11 steps) with the others at 0.5
std::vector<double> paramSensitivity(Engine& engine, int tier, const std::vector<float>& w,
                                     const std::vector<float>& audio);
// ESR of every combination over its whole output, ignoring the first second
std::vector<double> perComboEsr(Engine& engine, int tier, const std::vector<float>& w, const Dataset& ds);
// the same for the listed combinations only
// (minDen > 0: the target energy of a combination is floored at minDen, so a nearly silent combination is not flagged for
// an error that is tiny in absolute terms)
std::vector<double> perComboEsr(Engine& engine, int tier, const std::vector<float>& w, const Dataset& ds,
                                const std::vector<long>& combos, double minDen = 0);
// the energy (as in perComboEsr's denominator) of every combination's target
std::vector<double> targetEnergies(const Dataset& ds);

std::string pythonFloat(double v); // repr(float)
std::string perComboSummary(const std::vector<std::string>& names, const std::vector<std::vector<double>>& knobs,
                            const std::vector<double>& esr, const std::string& tier);
std::string perComboCsv(const std::vector<std::string>& names, const std::vector<std::vector<double>>& knobs,
                        const std::vector<double>& esr);
// largest output difference between two weight vectors of a tier on 8192 samples of noise
double outputDifference(Engine& engine, int tier, const std::vector<float>& a, const std::vector<float>& b);

} // namespace pnam
