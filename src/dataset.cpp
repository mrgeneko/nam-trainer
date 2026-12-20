// SPDX-License-Identifier: MIT
#include "dataset.h"
#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "align.h"
#include "audio_io.h"

namespace pnam {

std::vector<std::vector<std::string>> parseCsv(const std::string& text) {
	std::vector<std::vector<std::string>> rows;
	std::vector<std::string> row;
	std::string field;
	bool quoted = false, any = false;
	auto endRow = [&] {
		if (any || !field.empty() || !row.empty()) {
			row.push_back(field);
			rows.push_back(row);
		}
		row.clear();
		field.clear();
		any = false;
	};
	for (size_t i = 0; i < text.size(); i++) {
		const char c = text[i];
		if (quoted) {
			if (c != '"') field += c;
			else if (i + 1 < text.size() && text[i + 1] == '"') field += text[++i];
			else quoted = false;
		} else if (c == '"') quoted = any = true;
		else if (c == ',') { row.push_back(field); field.clear(); any = true; }
		else if (c == '\n') endRow();
		else if (c != '\r') field += c;
	}
	endRow();
	return rows;
}

Dataset::Dataset(const std::string& dir, long cropLen, double holdoutFrac, bool mmap) : crop_(cropLen) {
	const auto join = [&](const char* name) { return (std::filesystem::path(dir) / name).string(); };
	config = Json::parse(readFile(join("config.json")));
	for (const auto& k : config.at("knobs").items) paramNames.push_back(k.asString());
	if (paramNames.empty()) throw std::runtime_error("config.json: \"knobs\" is empty (0-knob datasets are not supported)");

	input = readWav(join("sweep.wav"));

	const std::string npy = join("outputs.npy");
	if (!std::filesystem::exists(npy))
		throw std::runtime_error("outputs.npy not found in " + dir + ": generate the dataset first (one row per knob setting)");
	NpyHeader h;
	if (mmap) {
		map_ = std::make_unique<MappedFile>(npy);
		h = parseNpy(map_->data(), map_->size(), npy);
		if (h.offset % alignof(float)) throw std::runtime_error(npy + ": misaligned data; use --no-mmap");
		outputs_ = reinterpret_cast<const float*>(map_->data() + h.offset);
	} else {
		const std::string file = readFile(npy);
		h = parseNpy(file.data(), file.size(), npy);
		loaded_.resize(h.rows * h.cols);
		std::memcpy(loaded_.data(), file.data() + h.offset, loaded_.size() * 4);
		outputs_ = loaded_.data();
	}
	outRows_ = h.rows;
	outLen_ = h.cols;

	const auto csv = parseCsv(readFile(join("params.csv")));
	if (csv.empty()) throw std::runtime_error("params.csv is empty");
	auto column = [&](const std::string& name) {
		const auto it = std::find(csv[0].begin(), csv[0].end(), name);
		if (it == csv[0].end()) throw std::runtime_error("params.csv: no column \"" + name + "\"");
		return static_cast<size_t>(it - csv[0].begin());
	};
	const size_t cOk = column("ok"), cIdx = column("idx");
	std::vector<size_t> cols;
	for (const auto& n : paramNames) cols.push_back(column(n));
	// successful rows, ordered by idx; outputs.npy is compacted, so row i belongs to the i-th of these
	std::vector<std::pair<long, std::vector<double>>> rows;
	for (size_t r = 1; r < csv.size(); r++) {
		const auto& f = csv[r];
		auto get = [&](size_t c) -> const std::string& {
			if (c >= f.size()) throw std::runtime_error("params.csv: short row " + std::to_string(r + 1));
			return f[c];
		};
		if (std::stol(get(cOk)) != 1) continue;
		std::vector<double> k;
		for (size_t c : cols) k.push_back(std::stod(get(c)));
		rows.emplace_back(std::stol(get(cIdx)), k);
	}
	std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
	if (rows.empty()) throw std::runtime_error("params.csv: no successful rows");
	if (rows.size() > outRows_)
		throw std::runtime_error("outputs.npy has fewer rows than params.csv has successful rows");
	for (const auto& r : rows) values_.insert(values_.end(), r.second.begin(), r.second.end());
	for (double v : values_) knobs_.push_back(static_cast<float>(v));
	nCombos_ = static_cast<long>(knobs_.size() / paramNames.size());

	buildHoldout(holdoutFrac);

	// spot check for identical outputs (param_train warns too, on a random sample of rows)
	const long nc = numCombos(), take = std::min<long>(20, nc);
	for (long i = 0; i < take; i++)
		for (long j = i + 1; j < take; j++) {
			const float *a = output(i * nc / take), *b = output(j * nc / take);
			size_t t = 0;
			while (t < outLen_ && std::fabs(a[t] - b[t]) < 1e-7f) t++;
			if (t == outLen_)
				std::fprintf(stderr, "WARNING: outputs %ld and %ld are identical -- dataset may be invalid\n",
				             i * nc / take, j * nc / take);
		}
}

Dataset::Dataset(const std::string& dir, long cropLen, double holdoutFrac, long delay, StaticTag) : crop_(cropLen) {
	lead_ = historyLength();
	namespace fs = std::filesystem;
	const auto join = [&](const char* name) { return (fs::path(dir) / name).string(); };
	if (!fs::is_directory(dir)) throw std::runtime_error("dataset folder not found: " + dir);
	config = fs::exists(join("config.json")) ? Json::parse(readFile(join("config.json"))) : Json::object();
	config.set("static", Json(true));
	const std::string inPath = fs::exists(join("input.wav")) ? join("input.wav") : join("sweep.wav");
	if (!fs::exists(inPath)) throw std::runtime_error(dir + ": input.wav (or sweep.wav) not found");
	if (!fs::exists(join("target.wav"))) throw std::runtime_error(dir + ": target.wav not found");
	// the exported model is labelled 48 kHz, so other rates would play wrong
	const auto load = [](const std::string& path) {
		int rate = 0;
		std::vector<float> x = readWav(path, &rate);
		if (rate != 48000)
			throw std::runtime_error(path + " is " + std::to_string(rate) + " Hz; the recordings must be 48000 Hz");
		return x;
	};
	input = load(inPath);
	loaded_ = load(join("target.wav"));
	const auto silent = [](const std::vector<float>& x) {
		return std::all_of(x.begin(), x.end(), [](float v) { return std::fabs(v) < 1e-5f; });
	};
	if (silent(input)) throw std::runtime_error(inPath + " is silent");
	if (silent(loaded_)) throw std::runtime_error(join("target.wav") + " is silent: check the render or recording");
	// the target lags the input by `delay` samples: drop the input's tail or the target's head so they line up
	if (delay > 0) {
		if (static_cast<size_t>(delay) >= loaded_.size()) throw std::runtime_error("--static-delay is longer than the target");
		loaded_.erase(loaded_.begin(), loaded_.begin() + delay);
	} else if (delay < 0) {
		if (static_cast<size_t>(-delay) >= input.size()) throw std::runtime_error("--static-delay is longer than the input");
		input.erase(input.begin(), input.begin() - delay);
	}
	// Only a warning: a microphone or a filter can delay a response for real. A few samples are normal and learnable.
	if (const auto lag = estimateLag(input, loaded_); lag && (*lag < -8 || *lag > 32))
		std::fprintf(stderr, "  WARNING: the target appears to %s the input by about %ld samples%s; try --static-delay %ld\n",
		             *lag < 0 ? "LEAD" : "lag", std::labs(*lag), delay ? " after --static-delay" : "", delay + *lag);
	outputs_ = loaded_.data();
	outRows_ = 1;
	outLen_ = loaded_.size();
	nCombos_ = 1;
	// validation takes HOLDOUT_BLOCKS pieces, each at least one crop long
	if (holdoutFrac > 0 && static_cast<long>(signalLength() * holdoutFrac) / HOLDOUT_BLOCKS < crop_) {
		const long need = static_cast<long>(std::ceil(static_cast<double>(crop_) * HOLDOUT_BLOCKS / holdoutFrac));
		char text[200];
		std::snprintf(text, sizeof text, "the recording is too short: %.1f s, and these settings need at least %.1f s",
		              signalLength() / 48000.0, need / 48000.0);
		throw std::runtime_error(text);
	}
	if (input.size() != loaded_.size())
		std::fprintf(stderr, "  NOTE: input has %zu samples, target %zu; using the shorter\n", input.size(), loaded_.size());
	buildHoldout(holdoutFrac, true);
}

long Dataset::signalLength() const { return static_cast<long>(std::min(input.size(), outLen_)); }

void Dataset::buildHoldout(double frac, bool isStatic) {
	const long sigLen = signalLength();
	if (frac > 0) {
		long r0 = 0, r1 = sigLen;
		const Json* in = isStatic ? nullptr : config.find("input");
		const Json* br = in && in->type == Json::Object ? in->find("build_recipe") : nullptr;
		const Json* src = br && br->type == Json::Object ? br->find("source") : nullptr;
		const Json* args = br && br->type == Json::Object ? br->find("args") : nullptr;
		auto truthy = [](const Json* j) { return j && !j->isNull() && j->type == Json::Object && !j->members.empty(); };
		auto num = [](const Json& obj, const char* key) {
			const Json* j = obj.find(key);
			return j && !j->isNull() ? j->asNumber() : 0.0;
		};
		if (truthy(src) && truthy(args)) {
			const long sr = src->find("samplerate") ? static_cast<long>(src->at("samplerate").asNumber()) : 48000;
			r0 = static_cast<long>(std::nearbyint(num(*args, "lead_silence_s") * sr));
			long n = static_cast<long>(src->at("frames").asNumber());
			if (num(*args, "sweep_dur") != 0) n = std::min(n, static_cast<long>(sr * num(*args, "sweep_dur")));
			r1 = std::min(r0 + n, sigLen);
		} else if (!isStatic) {
			std::fprintf(stderr, "  WARNING: dataset has no build_recipe, so holdout blocks span the WHOLE recording "
			                     "and may include chirps; pass --holdout-frac 0 to disable.\n");
		}
		const long nb = HOLDOUT_BLOCKS;
		const long blk = static_cast<long>(sigLen * frac) / nb;
		const long slice = (r1 - r0) / nb;
		if (blk < crop_ || blk > slice)
			throw std::runtime_error((isStatic ? "a recording of " + std::to_string(sigLen) + " samples: " : std::string()) +
			                         "--holdout-frac gives " + std::to_string(nb) + " blocks of " + std::to_string(blk) +
			                         " samples, which must fit between crop_len " + std::to_string(crop_) + " and the " +
			                         std::to_string(slice) + "-sample slices of the source-sweep region");
		for (long i = 0; i < nb; i++) {
			const long lo = r0 + i * slice + (slice - blk) / 2;
			holdout_.emplace_back(lo, lo + blk);
		}
	}
	long pos = 0, total = 0;
	auto gap = [&](long a, long b) {
		if (b - a > crop_) {
			gaps_.emplace_back(a, b);
			total += b - a - crop_;
			cum_.push_back(total);
		}
	};
	for (const auto& h : holdout_) {
		gap(pos, h.first);
		pos = h.second;
	}
	gap(pos, sigLen);
	if (cum_.empty() && sigLen > crop_)
		throw std::runtime_error("no gap between holdout blocks is longer than crop_len; nothing left to train on");
}

std::vector<long> Dataset::stressStarts(long count) const {
	std::vector<long> picked;
	const long len = signalLength(), crop = crop_;
	if (count <= 0 || len < crop) return picked;
	const long hop = std::max(1L, crop / 4);
	std::vector<double> prefix(static_cast<size_t>(len) + 1, 0.0);
	for (long i = 0; i < len; i++) prefix[i + 1] = prefix[i] + static_cast<double>(input[i]) * input[i];
	std::vector<std::pair<double, long>> cand;
	for (long s = 0; s + crop <= len; s += hop) cand.emplace_back(prefix[s + crop] - prefix[s], s);
	std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
	for (const auto& [score, s] : cand) {
		if (static_cast<long>(picked.size()) >= count) break;
		bool free = true;
		for (long p : picked)
			if (std::labs(p - s) < crop) { free = false; break; }
		if (free) picked.push_back(s);
	}
	std::sort(picked.begin(), picked.end());
	return picked;
}

void Dataset::setHardStarts(std::vector<long> starts, double fraction) {
	hard_ = std::move(starts);
	std::sort(hard_.begin(), hard_.end());
	hardHop_ = std::max(1L, crop_ / 4);
	hardFrac_ = hard_.empty() ? 0 : std::min(1.0, std::max(0.0, fraction));
}

std::vector<long> Dataset::candidateStarts(long hop) const {
	std::vector<long> out;
	hop = std::max(1L, hop);
	const long jitter = std::max(1L, crop_ / 4);
	for (const auto& g : gaps_)
		for (long s = g.first; s + crop_ + jitter <= g.second; s += hop) out.push_back(s);
	return out;
}

long Dataset::drawTrainStart(NumpyRng& rng) const {
	if (hardFrac_ > 0 && !hard_.empty() && rng.randint(1000000u) < static_cast<uint32_t>(hardFrac_ * 1e6))
		return hard_[rng.randint(static_cast<uint32_t>(hard_.size()))] + static_cast<long>(rng.randint(static_cast<uint32_t>(hardHop_)));
	const long r = rng.randint(static_cast<uint32_t>(cum_.back()));
	const size_t g = std::upper_bound(cum_.begin(), cum_.end(), r) - cum_.begin();
	return gaps_[g].first + r - (g ? cum_[g - 1] : 0);
}

std::vector<long> Dataset::gridStarts() const {
	std::vector<long> r;
	for (const auto& g : gaps_)
		for (long a = g.first; a + crop_ <= g.second; a += crop_) r.push_back(a);
	return r;
}

void Dataset::fill(Batch& b, int e, long combo, long start) const {
	const long sigLen = signalLength();
	float* a = &b.audio[static_cast<size_t>(e) * (lead_ + crop_) + lead_];
	float* t = &b.target[static_cast<size_t>(e) * crop_];
	const float* out = output(combo);
	if (sigLen > crop_) {
		start = std::min(start, sigLen - crop_);
		std::copy(input.begin() + start, input.begin() + start + crop_, a);
		std::copy(out + start, out + start + crop_, t);
		const long have = std::min(start, lead_); // before the recording there is silence
		std::fill(a - lead_, a - have, 0.f);
		std::copy(input.begin() + start - have, input.begin() + start, a - have);
	} else {
		std::fill(a - lead_, a + crop_, 0.f);
		std::fill(t, t + crop_, 0.f);
		std::copy(input.begin(), input.begin() + sigLen, a);
		std::copy(out, out + sigLen, t);
	}
	if (numParams() > 0)
		std::copy(knobs(combo), knobs(combo) + numParams(), &b.knobs[static_cast<size_t>(e) * numParams()]);
}

long FixedWindows::start(long combo, int pass) {
	const long span = ds_.signalLength() - ds_.cropLen();
	if (span <= 0) return 0;
	const auto key = std::make_pair(combo, pass);
	const auto it = cache_.find(key);
	if (it != cache_.end()) return it->second;
	NumpyPcg64 rng({seed_, static_cast<uint64_t>(combo), static_cast<uint64_t>(pass)});
	long s;
	const auto& blocks = ds_.holdoutBlocks();
	if (!blocks.empty()) {
		const auto b = blocks[rng.integers(static_cast<uint32_t>(blocks.size()))];
		const long range = b.second - b.first - ds_.cropLen();
		if (range <= 0) throw std::runtime_error("holdout blocks must be longer than crop_len");
		s = b.first + rng.integers(static_cast<uint32_t>(range));
	} else {
		s = rng.integers(static_cast<uint32_t>(span));
	}
	cache_[key] = s;
	return s;
}

static long randomStart(const Dataset& ds, NumpyRng& numpy) {
	return ds.signalLength() > ds.cropLen() ? ds.drawTrainStart(numpy) : 0;
}

std::vector<Crop> planTrainEpoch(const Dataset& ds, const std::vector<long>& trainIdx, long items, TorchRng& torch,
                                 NumpyRng& numpy, bool grid) {
	// torch draws, per DataLoader iteration: the iterator's base seed, then the sampler's own seed
	torch.randomInt64();
	TorchRng sampler(static_cast<uint64_t>(torch.randomInt64()));
	std::vector<Crop> plan(items);
	if (grid) {
		const auto starts = ds.gridStarts();
		if (starts.empty()) throw std::runtime_error("--grid-sampling: no whole crop fits between the holdout blocks");
		const auto perm = torch.randperm(static_cast<long>(starts.size()));
		for (long i = 0; i < items; i++) plan[i] = {trainIdx[0] % ds.numCombos(), starts[perm[i % perm.size()]]};
		return plan;
	}
	for (auto& c : plan) {
		c.combo = trainIdx[sampler.below(static_cast<uint32_t>(trainIdx.size()))] % ds.numCombos();
		c.start = randomStart(ds, numpy);
		if (ds.focusFraction() > 0 && numpy.randint(1000000u) < static_cast<uint32_t>(ds.focusFraction() * 1e6))
			c.combo = ds.focus()[numpy.randint(static_cast<uint32_t>(ds.focus().size()))];
		if (ds.pinnedFraction() > 0 && numpy.randint(1000000u) < static_cast<uint32_t>(ds.pinnedFraction() * 1e6)) {
			ds.notePinnedDrawn();
			const Crop& p = ds.pinned()[numpy.randint(static_cast<uint32_t>(ds.pinned().size()))];
			const long jitter = ds.cropLen() / 8;
			c.combo = p.combo;
			c.start = std::min(std::max(0L, p.start + static_cast<long>(numpy.randint(static_cast<uint32_t>(2 * jitter + 1))) - jitter),
			                   std::max(0L, ds.signalLength() - ds.cropLen()));
		}
	}
	return plan;
}

std::vector<std::vector<Crop>> planHoldout(const Dataset& ds, long batch) {
	std::vector<std::vector<Crop>> plan;
	for (const auto& b : ds.holdoutBlocks())
		for (long a = b.first; a + ds.cropLen() <= b.second; a += ds.cropLen()) {
			if (plan.empty() || static_cast<long>(plan.back().size()) == batch) plan.emplace_back();
			plan.back().push_back({0, a});
		}
	if (plan.empty()) throw std::runtime_error("--static: no whole crop fits in the held-out region");
	return plan;
}

std::vector<std::vector<Crop>> planValidation(const Dataset& ds, const std::vector<long>& valIdx, long batch,
                                              long passes, FixedWindows* windows, TorchRng& torch, NumpyRng& numpy) {
	const long nVal = static_cast<long>(valIdx.size());
	const long batches = nVal >= batch ? nVal / batch : 1;
	std::vector<std::vector<Crop>> plan;
	for (long pass = 0; pass < passes; pass++) {
		torch.randomInt64(); // the DataLoader iterator's base seed
		for (long k = 0; k < batches; k++) {
			std::vector<Crop> b(std::min(batch, nVal - k * batch));
			for (size_t e = 0; e < b.size(); e++) {
				b[e].combo = valIdx[k * batch + e] % ds.numCombos();
				b[e].start = windows ? windows->start(b[e].combo, static_cast<int>(pass)) : randomStart(ds, numpy);
			}
			plan.push_back(std::move(b));
		}
	}
	return plan;
}

Split groupedRandomSplit(long nSamples, long nGroups, double valSplit, uint64_t seed) {
	Split s;
	if (nGroups <= 0 || nSamples == 0 || valSplit <= 0) {
		for (long i = 0; i < nSamples; i++) s.train.push_back(i);
		return s;
	}
	TorchRng g(seed);
	for (long group = 0; group < nGroups; group++) {
		std::vector<long> members;
		for (long i = group; i < nSamples; i += nGroups) members.push_back(i);
		const long count = static_cast<long>(members.size());
		const long nVal = std::min(static_cast<long>(std::ceil(count * valSplit)), std::max(0L, count - 1));
		if (nVal == 0) {
			s.train.insert(s.train.end(), members.begin(), members.end());
			continue;
		}
		const auto perm = g.randperm(count);
		for (long i = 0; i < count; i++) (i < nVal ? s.val : s.train).push_back(members[perm[i]]);
	}
	return s;
}

} // namespace pnam
