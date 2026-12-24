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
#ifdef PNAM_WITH_GPU
#include "gpu_tier.h"
#endif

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

std::vector<std::vector<float>> windowPeaks(const std::vector<std::vector<float>>& renders, long chunk, int rate, bool dcBlocked,
                                            const std::string& stat) {
	const bool rms = stat == "rms";
	if (!rms && stat != "peak") throw std::runtime_error("--stat is peak or rms");
	std::vector<std::vector<float>> peaks;
	peaks.reserve(renders.size());
	const float inf = std::numeric_limits<float>::infinity();
	for (const auto& r : renders) {
		const long windows = chunk > 0 ? static_cast<long>(r.size()) / chunk : 0;
		std::vector<double> y(r.begin(), r.end());
		if (dcBlocked) dcBlock(y, rate);
		std::vector<float> p(windows);
		for (long w = 0; w < windows; w++) {
			double m = 0, sum = 0;
			bool bad = false;
			for (long t = w * chunk; t < (w + 1) * chunk; t++) {
				const double v = std::fabs(y[t]);
				if (!std::isfinite(v)) bad = true;
				else { m = std::max(m, v); sum += v * v; }
			}
			p[w] = bad ? inf : static_cast<float>(rms ? std::sqrt(sum / static_cast<double>(chunk)) : m);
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

// the file and the one-line report
static int finishScan(const Options& opt, const std::vector<float>& out, long tiers, size_t corners, long windows, bool gpu) {
	writeNpy(opt.scanOut, out, {tiers, static_cast<long>(corners), windows});
	float worst = 0;
	for (float v : out) worst = std::max(worst, v);
	std::fprintf(stderr, "scan: %ld tier(s) x %zu corner(s) x %ld window(s) of %.3g s on %s; worst peak %g -> %s\n", tiers, corners, windows,
	             opt.scanChunkS, gpu ? "vulkan" : "cpu", static_cast<double>(worst), opt.scanOut.c_str());
	return 0;
}

#ifdef PNAM_WITH_GPU
// The largest granule (samples) that divides the window, at most 4096: the device reduces per granule and the host adds them up.
static long granuleOf(long chunk) {
	for (long g = std::min<long>(4096, chunk); g >= 1; g--)
		if (chunk % g == 0) return g;
	return 1;
}

// Vulkan: per tier, gpu::scan renders every corner on an inference arena and reduces on the device; the granules are combined
// into windows here (+inf: any non-finite granule, as the CPU path's windowPeaks).
static void gpuScan(const Options& opt, const NamModel& m, const std::vector<float>& clip, const std::vector<std::vector<float>>& corners,
                    long chunk, int rate, long windows, std::vector<float>& out) {
	const long G = granuleOf(chunk), L = G * std::max<long>(1, 32768 / G), S = L / G, per = chunk / G;
	if (G < 64) throw std::runtime_error("--chunk-s: the window length has no divisor of at least 64 samples; use another --chunk-s or --device cpu");
	const long n = static_cast<long>(clip.size()), nc = static_cast<long>(corners.size());
	const long nSeg = (n + L - 1) / L * S;
	const double a = 1.0 - 2.0 * M_PI * 20.0 / rate;
	const bool rms = opt.scanStat == "rms";
	for (size_t t = 0; t < m.layouts.size(); t++) {
		std::vector<float> segMax, segSumsq;
		gpu::scan(m.layouts[t], m.weights[t].data(), clip.data(), n, corners, L, G, opt.scanDcBlock, a, opt.scanGroup, segMax, segSumsq);
		for (long c = 0; c < nc; c++)
			for (long w = 0; w < windows; w++) {
				double mx = 0, ss = 0;
				bool bad = false;
				for (long q = w * per; q < (w + 1) * per; q++) {
					const float sm = segMax[static_cast<size_t>(c) * nSeg + q], sq = segSumsq[static_cast<size_t>(c) * nSeg + q];
					if (!std::isfinite(sm) || (rms && !std::isfinite(sq))) bad = true; // (a finite peak above 1e19 overflows the float sum of squares; only an rms needs it)
					mx = std::max<double>(mx, sm);
					ss += sq;
				}
				out[(static_cast<long>(t) * nc + c) * windows + w] =
				    bad ? std::numeric_limits<float>::infinity() : static_cast<float>(rms ? std::sqrt(ss / static_cast<double>(chunk)) : mx);
			}
	}
}
#endif

int scan(const Options& opt) {
	const NamModel m = readNam(opt.scanModel);
	int rate = 48000;
	const std::vector<float> clip = readWav(opt.scanClip, &rate);
	if (rate != 48000) throw std::runtime_error("the clip must be 48 kHz (it is " + std::to_string(rate) + ")");
	const long P = static_cast<long>(m.paramNames.size());
	const auto corners = readCorners(opt.scanCorners, P);
	const long chunk = static_cast<long>(std::llround(opt.scanChunkS * rate));
	if (chunk < 1) throw std::runtime_error("--chunk-s is shorter than one sample");
	const long windows = static_cast<long>(clip.size()) / chunk;
	if (windows < 1) throw std::runtime_error("the clip is shorter than one --chunk-s window");
	const bool gpu = opt.device == "vulkan";
	const long threads = opt.threads > 0 ? opt.threads : static_cast<long>(std::max(1u, std::thread::hardware_concurrency()));
	const long tiers = static_cast<long>(m.layouts.size());
	std::vector<float> out(static_cast<size_t>(tiers) * corners.size() * windows);
	if (gpu) {
#ifdef PNAM_WITH_GPU
		gpuScan(opt, m, clip, corners, chunk, rate, windows, out);
		return finishScan(opt, out, tiers, corners.size(), windows, true);
#else
		throw std::runtime_error("--device vulkan needs a build with PNAM_GPU=ON");
#endif
	}
	Engine engine(m.layouts, static_cast<int>(threads), false);
	// the renders of a group of corners are held at once: at most about 1 GiB of them (700 corners of a 44 s clip would be 6 GiB)
	const long group = opt.scanGroup > 0 ? opt.scanGroup : std::max<long>(1, (1L << 28) / std::max<long>(1, static_cast<long>(clip.size())));
	const long nc = static_cast<long>(corners.size());
	for (long t = 0; t < tiers; t++)
		for (long c0 = 0; c0 < nc; c0 += group) {
			const std::vector<std::vector<float>> sub(corners.begin() + c0, corners.begin() + std::min(nc, c0 + group));
			const auto renders = engine.renderMany(static_cast<int>(t), m.weights[t], clip, sub);
			const auto peaks = windowPeaks(renders, chunk, rate, opt.scanDcBlock, opt.scanStat);
			for (size_t c = 0; c < peaks.size(); c++)
				std::copy(peaks[c].begin(), peaks[c].end(), out.begin() + (t * nc + c0 + static_cast<long>(c)) * windows);
		}
	return finishScan(opt, out, tiers, corners.size(), windows, false);
}

} // namespace pnam
