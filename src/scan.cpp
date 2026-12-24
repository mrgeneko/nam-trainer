// SPDX-License-Identifier: MIT
#include "scan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>
#include <stdexcept>

#include "audio_io.h"
#include "export.h"

namespace pnam {

void dcBlock(std::vector<double>& y, int rate) {
	const double a = 1.0 - 2.0 * M_PI * 20.0 / rate;
	double prevIn = 0, prevOut = 0;
	for (auto& v : y) {
		const double x = v;
		prevOut = x - prevIn + a * prevOut;
		prevIn = x;
		v = prevOut;
	}
}

std::vector<std::vector<float>> windowPeaks(const std::vector<std::vector<float>>& renders, long chunk, int rate, bool dcBlocked) {
	std::vector<std::vector<float>> peaks;
	peaks.reserve(renders.size());
	const float inf = std::numeric_limits<float>::infinity();
	for (const auto& r : renders) {
		const long windows = chunk > 0 ? static_cast<long>(r.size()) / chunk : 0;
		std::vector<double> y(r.begin(), r.end());
		if (dcBlocked) dcBlock(y, rate);
		std::vector<float> p(windows);
		for (long w = 0; w < windows; w++) {
			double m = 0;
			bool bad = false;
			for (long t = w * chunk; t < (w + 1) * chunk; t++) {
				const double v = std::fabs(y[t]);
				if (!std::isfinite(v)) bad = true;
				else m = std::max(m, v);
			}
			p[w] = bad ? inf : static_cast<float>(m);
		}
		peaks.push_back(std::move(p));
	}
	return peaks;
}

std::vector<std::vector<float>> readCorners(const std::string& path, long params) {
	std::ifstream in(path);
	if (!in) throw std::runtime_error("cannot read " + path);
	std::vector<std::vector<float>> rows;
	std::string line;
	long lineNo = 0;
	while (std::getline(in, line)) {
		lineNo++;
		if (!line.empty() && line.back() == '\r') line.pop_back();
		if (line.find_first_not_of(" \t") == std::string::npos) continue;
		std::vector<float> row;
		std::stringstream s(line);
		std::string cell;
		bool numeric = true;
		while (std::getline(s, cell, ',')) {
			char* end = nullptr;
			const double v = std::strtod(cell.c_str(), &end);
			if (end == cell.c_str() || *end) { numeric = false; break; }
			row.push_back(static_cast<float>(v));
		}
		if (!numeric) {
			if (rows.empty() && lineNo == 1) continue; // header
			throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": not a number");
		}
		if (static_cast<long>(row.size()) != params)
			throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": " + std::to_string(row.size()) +
			                         " values, the model has " + std::to_string(params) + " parameters");
		rows.push_back(std::move(row));
	}
	if (rows.empty()) throw std::runtime_error(path + " has no corners");
	return rows;
}

void writeNpy(const std::string& path, const std::vector<float>& data, const std::vector<long>& shape) {
	std::string shp = "(";
	for (size_t i = 0; i < shape.size(); i++) shp += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
	shp += ")";
	std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shp + ", }";
	while ((10 + hdr.size() + 1) % 64) hdr += ' ';
	hdr += '\n';
	std::ofstream f(path, std::ios::binary);
	if (!f) throw std::runtime_error("cannot write " + path);
	f.write("\x93NUMPY\x01\x00", 8);
	const unsigned short n = static_cast<unsigned short>(hdr.size());
	f.put(static_cast<char>(n & 0xff)).put(static_cast<char>(n >> 8));
	f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
	if (!f) throw std::runtime_error("write failed: " + path);
}

int scan(const Options& opt) {
	const NamModel m = readNam(opt.scanModel);
	int rate = 48000;
	const std::vector<float> clip = readWav(opt.scanClip, &rate);
	if (rate != 48000) throw std::runtime_error("the clip must be 48 kHz (it is " + std::to_string(rate) + ")");
	const long P = static_cast<long>(m.paramNames.size());
	const auto corners = readCorners(opt.scanCorners, P);
	const long chunk = static_cast<long>(std::llround(opt.scanChunkS * rate));
	const long windows = static_cast<long>(clip.size()) / chunk;
	if (windows < 1) throw std::runtime_error("the clip is shorter than one --chunk-s window");
	const bool gpu = opt.device == "vulkan";
	const long threads = opt.threads > 0 ? opt.threads : static_cast<long>(std::max(1u, std::thread::hardware_concurrency()));
	Engine engine(m.layouts, static_cast<int>(threads), gpu);
	const long tiers = static_cast<long>(m.layouts.size());
	std::vector<float> out(static_cast<size_t>(tiers) * corners.size() * windows);
	for (long t = 0; t < tiers; t++) {
		const auto renders = engine.renderMany(static_cast<int>(t), m.weights[t], clip, corners);
		const auto peaks = windowPeaks(renders, chunk, rate, opt.scanDcBlock);
		for (size_t c = 0; c < corners.size(); c++)
			std::copy(peaks[c].begin(), peaks[c].end(), out.begin() + (t * static_cast<long>(corners.size()) + static_cast<long>(c)) * windows);
	}
	writeNpy(opt.scanOut, out, {tiers, static_cast<long>(corners.size()), windows});
	float worst = 0;
	for (float v : out) worst = std::max(worst, v);
	std::fprintf(stderr, "scan: %ld tier(s) x %zu corner(s) x %ld window(s) of %.3g s on %s; worst peak %g -> %s\n", tiers, corners.size(),
	             windows, opt.scanChunkS, gpu ? "vulkan" : "cpu", static_cast<double>(worst), opt.scanOut.c_str());
	return 0;
}

} // namespace pnam
