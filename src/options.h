// SPDX-License-Identifier: MIT
// Command line, mirroring param_train.py's. Anything not implemented is an error.
#pragma once
#include <string>
#include <vector>

#include "json.h"

namespace pnam {

struct Options {
	std::string dataset, output, checkpointDir, resume, logCsv, modeledBy;
	long epochs = 100;
	long restartPeriod = 50, restartMult = 2;
	long restartMaxPeriod = 0; bool restartMaxGiven = false;
	double restartDecay = 0.97;
	long staleCycles = 0; bool staleCyclesGiven = false;
	long staleEpochs = 0; bool staleEpochsGiven = false;
	// --plateau-gain G: stop once the best validation ESR improved by less than G (a fraction, e.g. 0.025) over the last
	// --plateau-window epochs (0 = 12% of --epochs), only after --plateau-arm-epoch epochs (-1 = half of --epochs) and
	// once the learning rate is below --plateau-arm-lr x its initial value. 0 = off.
	double plateauGain = 0, plateauArmLr = 0.2;
	long plateauWindow = 0, plateauArmEpoch = -1;
	long batchSize = 16;
	double lr = 3e-4, filmLrMult = 5.0;
	long cropLen = 44100, stepsPerEpoch = 50;
	long repeats = 0; bool repeatsGiven = false;
	double holdoutFrac = 0.1, valSplit = 0.05, restartLrFloor = 1e-6;
	bool fixedValWindows = false;
	bool gridSampling = false;
	bool progressJson = false; // --progress json: one JSON object per line on stdout
	long valPasses = 4;
	std::string loss = "esr";
	double preEmph = 0.85, esrFloor = 0.05, mrstftWeight = 0.1;
	long seed = 42;
	double clipNorm = 1.0;
	bool cycleCheckpoints = true, mmap = true;
	long threads = 0;
	std::string gpuPrecision = "fp32"; // fp16: half-precision activations in the Vulkan training steps (--gpu-precision)
	std::string device = "cpu"; // cpu, or vulkan (--device vulkan, needs a build with PNAM_GPU=ON)
	std::vector<int> widths = {8}; // sorted, unique; default one width-8 tier
	std::vector<std::string> tierLabels() const; // param_train's: lite, w<N>..., full
	long condHidden = -1; // -1 = auto: defaultCondHidden(numParams), resolved once the dataset is loaded
	bool perTierClip = false, skipNonfiniteGrad = false, spectralNorm = false, traceWeights = false;
	bool skipParamSensitivity = false, skipPerComboEsr = false;
	double rollbackFactor = 0, rollbackLrScale = 0.5;
	long rollbackEvery = 25, rollbackPatience = 1, rollbackLrRecover = 0, maxRollbacks = 5;
	// stability extras, all off by default
	long stressValWindows = 0, stressValCombos = 32; // validate also on the N loudest input windows of M combos
	double stressFactor = 5;                         // stress ESR beyond this x its best (or non-finite) = unhealthy
	double stepSkipFactor = 0;                       // skip an update whose loss is above this x the running median
	long rollbackSpikeSteps = 0;                     // an epoch with this many spiked steps counts as diverged
	double hardCropFraction = 0, hardCropTop = 0.05;  // this share of training crops starts in the hardest `top` windows
	std::string dumpWeightsDir, probeWeights, probeLayers, scoreWeights;
	long learnFailures = 0;      // keep this many failed validation crops as pinned crops and stress checks
	double learnFraction = 0.1;  // share of the training crops replaced by them  // --dump-weights-dir DIR; --probe-weights A.bin,B.bin
	long hardCropEvery = 10, hardCropCombos = 16;     // re-pick them every N epochs, scored on M combinations
	long snapshotCalmEpochs = 0, snapshotKeep = 1;   // snapshot only after N spike-free epochs; keep this many
	long rollbackResetEpochs = 0;   // >0: the rollback budget counts rollbacks since the last N healthy epochs, not the run's total
	double exportGateFactor = 0;    // >0: export the newest best whose per-combination ESR has none above factor x the median
	long exportGateKeep = 8;        // ... choosing among this many most recent bests
	double bestGateFactor = 0;      // >0: a new best must keep every watched combination within factor x its validation ESR
	long bestGateScanEvery = 0, bestGateMaxWatch = 64, bestGateWarmup = 0, bestGateGiveUp = 0;
	double gateEnergyFloor = 0;  // the gates floor a combination's target energy at this fraction of the median, so a near-silent one is not flagged
	double bestGateLrRelax = 0;  // the best gate's factor is x (1 + this x lr / initial lr): loose while the learning rate is high  // every N epochs scan all combinations and watch the bad ones; cap
	std::string focusCombos;        // --focus-combos: combinations that make up --focus-fraction of the training crops (fine-tuning bad ones)
	double focusFraction = 0;
	std::string watchCombos;        // combinations watched from the start (comma-separated indices)
	std::vector<std::pair<std::string, double>> knobBoost;
	std::string initFrom;
	std::string loudnessRef;   // --loudness-ref WAV: write the measured loudness (all knobs 0.5) into the exported .nam metadata
	std::vector<std::string> freezeTiers;
	bool staticMode = false, widthsGiven = false; // --static: a zero-knob model from input.wav + target.wav
	long staticDelay = 0;
	double headScale = 0, lrGamma = 0; // --head-scale X: constant output scale; --lr-gamma G: exponential decay per epoch
	// --scan MODEL.param.nam: forward only, no dataset. Raw output peaks of every (corner, window) of --clip, see scan.h
	std::string scanModel, scanClip, scanCorners, scanOut;
	long scanGroup = 0; // corners rendered at a time (0 = as many as fit in about 1 GiB of renders)
	std::string scanStat = "peak"; // peak or rms of each window
	double scanChunkS = 5;
	bool scanDcBlock = true;
	bool help = false;
	Json toJson() const;
};

// Knob-encoder hidden size when --cond-hidden is not given: 8 for 3+ knobs, off below that. Measured on the
// 3-knob JCM900 set (six seeds); the 1-2 knob case is not measured.
inline long defaultCondHidden(long numParams) { return numParams >= 3 ? 8 : 0; }

// throws std::runtime_error on anything unknown, unsupported or malformed
Options parseOptions(const std::vector<std::string>& args);
std::string usageText();

} // namespace pnam
