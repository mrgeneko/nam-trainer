// SPDX-License-Identifier: MIT
// param_train.ParamDataset / FixedWindowVal / grouped_random_split.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine.h"
#include "json.h"
#include "mapped_file.h"
#include "rng.h"

namespace pnam {

struct Crop { long combo, start; };

class Dataset {
public:
	static constexpr int HOLDOUT_BLOCKS = 8;
	// dir holds sweep.wav, outputs.npy, params.csv, config.json
	Dataset(const std::string& dir, long cropLen, double holdoutFrac, bool mmap);
	// A static (zero-knob) capture: dir holds input.wav (or sweep.wav) and target.wav, and optionally config.json for the
	// metadata. `delay` samples is how far the target lags the input (negative: leads). One combo, no knobs.
	struct StaticTag {};
	Dataset(const std::string& dir, long cropLen, double holdoutFrac, long delay, StaticTag);

	Json config;                         // config.json
	std::vector<std::string> paramNames; // config "knobs"
	std::vector<float> input;            // sweep.wav
	int numParams() const { return static_cast<int>(paramNames.size()); }
	long numCombos() const { return nCombos_; }
	long cropLen() const { return crop_; }
	long lead() const { return lead_; }
	const float* knobs(long combo) const { return knobs_.empty() ? nullptr : &knobs_[combo * paramNames.size()]; }
	std::vector<double> knobValues(long combo) const { // as written in params.csv
		const auto from = values_.begin() + combo * static_cast<long>(paramNames.size());
		return {from, from + paramNames.size()};
	}
	const float* output(long combo) const { return outputs_ + static_cast<size_t>(combo) * outLen_; }
	long signalLength() const;          // usable samples: min(input, output row)
	const std::vector<std::pair<long, long>>& holdoutBlocks() const { return holdout_; }
	const std::vector<std::pair<long, long>>& trainGaps() const { return gaps_; }
	long drawTrainStart(NumpyRng& rng) const;
	// Pinned crops (combo, start) that a share `fraction` of the training crops are replaced by, each moved by up to
	// +-crop/8 samples. The trainer fills them with the validation crops that failed. Off (and no RNG draw) when empty.
	void setPinned(std::vector<Crop> crops, double fraction) { pinned_ = std::move(crops); pinnedFrac_ = pinned_.empty() ? 0 : fraction; }
	const std::vector<Crop>& pinned() const { return pinned_; }
	// --focus-combos: this fraction of the training crops is drawn from these combinations (random start), for fine-tuning a few bad ones
	void setFocus(std::vector<long> combos, double fraction) { focus_ = std::move(combos); focusFrac_ = focus_.empty() ? 0 : fraction; }
	const std::vector<long>& focus() const { return focus_; }
	double focusFraction() const { return focusFrac_; }
	void notePinnedDrawn() const { pinnedDrawn_++; }
	long takePinnedDrawn() const { const long v = pinnedDrawn_; pinnedDrawn_ = 0; return v; }  // draws since the last call
	double pinnedFraction() const { return pinnedFrac_; }
	// starts of the `count` loudest (input energy) non-overlapping crops, ascending: the data's own stress windows
	std::vector<long> stressStarts(long count) const;
	// Hard crops: `fraction` of the training crops start at one of `starts` (plus a jitter of up to crop/4), which the trainer
	// picks from the windows its model currently does worst on. Empty `starts` or fraction 0 switches it off
	void setHardStarts(std::vector<long> starts, double fraction);
	// starts every `hop` samples inside the training gaps, each with room for a crop and the jitter
	std::vector<long> candidateStarts(long hop) const;
	size_t hardCount() const { return hard_.size(); }
	const std::vector<long>& hardStarts() const { return hard_; }
	// non-overlapping crop starts tiling each gap between holdout blocks from its first sample (the official trainer's segments)
	std::vector<long> gridStarts() const;
	// copy one crop into slot e of the batch (zero-padded if the signal is shorter than the crop)
	void fill(Batch& b, int e, long combo, long start) const;

private:
	long crop_, nCombos_ = 0;
	long lead_ = 0; // static: input history before each crop (0 matches param_train.py)
	std::vector<float> knobs_, loaded_;
	std::vector<double> values_;
	std::unique_ptr<MappedFile> map_;
	const float* outputs_ = nullptr;
	size_t outRows_ = 0, outLen_ = 0;
	std::vector<std::pair<long, long>> holdout_, gaps_;
	std::vector<long> cum_;
	std::vector<long> hard_;
	std::vector<Crop> pinned_;
	std::vector<long> focus_;
	double focusFrac_ = 0;
	mutable long pinnedDrawn_ = 0;
	double pinnedFrac_ = 0;
	double hardFrac_ = 0;
	long hardHop_ = 1;
	void buildHoldout(double frac, bool isStatic = false);
};

class FixedWindows {
public:
	FixedWindows(const Dataset& ds, uint64_t seed) : ds_(ds), seed_(seed) {}
	long start(long combo, int pass);

private:
	const Dataset& ds_;
	uint64_t seed_;
	std::map<std::pair<long, int>, long> cache_;
};

// The crops of one training epoch (param_train's RandomSampler with replacement, then a crop draw per item), in order.
std::vector<Crop> planTrainEpoch(const Dataset& ds, const std::vector<long>& trainIdx, long items, TorchRng& torch,
                                 NumpyRng& numpy, bool grid = false);
// One validation: `passes` passes over valIdx in batches; the partial batch is dropped unless it is the only one.
// With `windows` null the crops are drawn afresh from the numpy stream.
std::vector<std::vector<Crop>> planValidation(const Dataset& ds, const std::vector<long>& valIdx, long batch,
                                              long passes, FixedWindows* windows, TorchRng& torch, NumpyRng& numpy);

// Static validation: the non-overlapping crops of every holdout block, in batches (the last may be partial).
std::vector<std::vector<Crop>> planHoldout(const Dataset& ds, long batch);

struct Split { std::vector<long> train, val; };
// indices over [0, nSamples); index % nGroups is the knob combo
Split groupedRandomSplit(long nSamples, long nGroups, double valSplit, uint64_t seed);

// CSV with RFC 4180 quoting: rows of fields
std::vector<std::vector<std::string>> parseCsv(const std::string& text);

} // namespace pnam
