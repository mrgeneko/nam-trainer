// SPDX-License-Identifier: MIT
#include "report.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "rng.h"

namespace pnam {

std::vector<double> paramSensitivity(Engine& engine, int tier, const std::vector<float>& w,
                                     const std::vector<float>& audio) {
	constexpr int STEPS = 11;
	const int P = engine.layouts()[tier].P;
	Batch b;
	b.T = static_cast<long>(audio.size());
	b.B = STEPS + 1; // row 0: every knob at 0.5
	for (int e = 0; e < b.B; e++) b.audio.insert(b.audio.end(), audio.begin(), audio.end());
	std::vector<double> result;
	std::vector<float> out;
	for (int p = 0; p < P; p++) {
		b.knobs.assign(static_cast<size_t>(b.B) * P, 0.5f);
		for (int s = 0; s < STEPS; s++)
			b.knobs[static_cast<size_t>(s + 1) * P + p] = static_cast<float>(static_cast<double>(s) / (STEPS - 1));
		engine.forward(tier, w, b, out);
		float m = 0;
		for (int s = 1; s < b.B; s++)
			for (long t = 0; t < b.T; t++) m = std::max(m, std::fabs(out[s * b.T + t] - out[t]));
		result.push_back(m);
	}
	return result;
}

std::vector<double> targetEnergies(const Dataset& ds) {
	constexpr long WARMUP = 48000;
	const long n = ds.signalLength();
	std::vector<double> e(static_cast<size_t>(ds.numCombos()), 0.0);
	for (long c = 0; c < ds.numCombos(); c++) {
		const float* target = ds.output(c);
		double den = 0;
		for (long t = WARMUP; t < n; t++) den += static_cast<double>(target[t] * target[t]);
		e[static_cast<size_t>(c)] = den;
	}
	return e;
}

std::vector<double> perComboEsr(Engine& engine, int tier, const std::vector<float>& w, const Dataset& ds,
                                const std::vector<long>& combos, double minDen) {
	constexpr long WARMUP = 48000;
	const long n = ds.signalLength();
	const std::vector<float> audio(ds.input.begin(), ds.input.begin() + n);
	std::vector<double> result;
	for (long c : combos) {
		const std::vector<float> knobs(ds.knobs(c), ds.knobs(c) + ds.numParams());
		const auto y = engine.render(tier, w, audio, knobs);
		const float* target = ds.output(c);
		double num = 0, den = 0;
		for (long t = WARMUP; t < n; t++) {
			const float d = y[t] - target[t];
			num += static_cast<double>(d * d);
			den += static_cast<double>(target[t] * target[t]);
		}
		result.push_back(num / (std::max(den, minDen) + 1e-12));
	}
	return result;
}

std::vector<double> perComboEsr(Engine& engine, int tier, const std::vector<float>& w, const Dataset& ds) {
	std::vector<long> all(static_cast<size_t>(ds.numCombos()));
	for (long c = 0; c < ds.numCombos(); c++) all[static_cast<size_t>(c)] = c;
	return perComboEsr(engine, tier, w, ds, all);
}

std::string pythonFloat(double v) {
	if (std::isnan(v)) return "nan";
	if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
	// shortest digit string that reads back as v
	char b[40];
	int precision = 0;
	do std::snprintf(b, sizeof b, "%.*e", precision, v);
	while (std::strtod(b, nullptr) != v && ++precision < 17);
	const std::string s = b;
	const size_t e = s.find('e');
	const int exp = std::atoi(s.c_str() + e + 1);
	if (exp < -4 || exp >= 16) return s; // same "1.5e-05" layout as Python
	std::snprintf(b, sizeof b, "%.*f", std::max(1, precision - exp), v);
	return b;
}

namespace {

std::string dict(const std::vector<std::string>& names, const std::vector<double>& knobs, double esr) {
	auto quoted = [](const std::string& s) {
		const char q = s.find('\'') != std::string::npos && s.find('"') == std::string::npos ? '"' : '\'';
		std::string r(1, q);
		for (char c : s) {
			if (c == q || c == '\\') r += '\\';
			r += c;
		}
		return r + q;
	};
	std::string r = "{";
	for (size_t i = 0; i < names.size(); i++) r += quoted(names[i]) + ": " + pythonFloat(knobs[i]) + ", ";
	return r + "'esr': " + pythonFloat(esr) + "}";
}

} // namespace

std::string perComboSummary(const std::vector<std::string>& names, const std::vector<std::vector<double>>& knobs,
                            const std::vector<double>& esr, const std::string& tier) {
	std::vector<size_t> order(esr.size());
	std::iota(order.begin(), order.end(), size_t{0});
	std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return esr[a] < esr[b]; });
	const size_t n = order.size();
	double mean = 0, var = 0;
	for (double e : esr) mean += e / n;
	for (double e : esr) var += (e - mean) * (e - mean) / n;
	const double median = (esr[order[(n - 1) / 2]] + esr[order[n / 2]]) / 2;
	char stats[160];
	std::snprintf(stats, sizeof stats, "  mean=%.6f  median=%.6f  std=%.6f", mean, median, std::sqrt(var));
	return tier + " tier, " + std::to_string(n) + " combinations\n  best:   " +
	       dict(names, knobs[order.front()], esr[order.front()]) + "\n  worst:  " +
	       dict(names, knobs[order.back()], esr[order.back()]) + "\n" + stats;
}

std::string perComboCsv(const std::vector<std::string>& names, const std::vector<std::vector<double>>& knobs,
                        const std::vector<double>& esr) {
	auto field = [](const std::string& s) {
		if (s.find_first_of(",\"\r\n") == std::string::npos) return s;
		std::string r = "\"";
		for (char c : s) {
			if (c == '"') r += '"';
			r += c;
		}
		return r + "\"";
	};
	std::string out;
	for (const auto& n : names) out += field(n) + ",";
	out += "esr\r\n";
	for (size_t i = 0; i < esr.size(); i++) {
		for (double k : knobs[i]) out += pythonFloat(k) + ",";
		out += pythonFloat(esr[i]) + "\r\n";
	}
	return out;
}

double outputDifference(Engine& engine, int tier, const std::vector<float>& a, const std::vector<float>& b) {
	TorchRng rng(0);
	Batch x;
	x.B = 1;
	x.T = 8192;
	x.audio.resize(x.T);
	rng.normal(x.audio.data(), x.audio.size(), 0.0, 1.0);
	x.knobs.resize(engine.layouts()[tier].P);
	for (auto& k : x.knobs) k = rng.uniform01();
	std::vector<float> ya, yb;
	engine.forward(tier, a, x, ya);
	engine.forward(tier, b, x, yb);
	double m = 0;
	for (long t = 0; t < x.T; t++) m = std::max(m, static_cast<double>(std::fabs(ya[t] - yb[t])));
	return m;
}

} // namespace pnam
