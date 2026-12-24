// SPDX-License-Identifier: MIT
#include "options.h"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

#include "model.h"

namespace pnam {

namespace {

long toLong(const std::string& name, const std::string& v) {
	char* end = nullptr;
	errno = 0;
	const long r = std::strtol(v.c_str(), &end, 10);
	if (v.empty() || *end || errno) throw std::runtime_error(name + ": expected an integer, got '" + v + "'");
	return r;
}
double toDouble(const std::string& name, const std::string& v) {
	char* end = nullptr;
	const double r = std::strtod(v.c_str(), &end);
	if (v.empty() || *end || !std::isfinite(r)) throw std::runtime_error(name + ": expected a number, got '" + v + "'");
	return r;
}

// options of param_train.py that this trainer does not implement
const std::set<std::string> UNSUPPORTED = {"--lora-rank", "--output-limit"};

std::vector<std::string> split(const std::string& v) { // comma list, blanks trimmed, empty entries dropped
	std::vector<std::string> out;
	size_t a = 0;
	while (a <= v.size()) {
		size_t b = v.find(',', a);
		if (b == std::string::npos) b = v.size();
		const size_t first = v.find_first_not_of(" \t", a), last = v.find_last_not_of(" \t", b ? b - 1 : 0);
		if (first != std::string::npos && first < b) out.push_back(v.substr(first, last - first + 1));
		a = b + 1;
	}
	return out;
}

} // namespace

std::vector<std::string> Options::tierLabels() const {
	std::vector<std::string> l;
	for (size_t i = 0; i < widths.size(); i++)
		l.push_back(widths.size() == 1 || i + 1 == widths.size() ? "full"
		            : i == 0                                     ? "lite"
		                                                         : "w" + std::to_string(widths[i]));
	return l;
}

Options parseOptions(const std::vector<std::string>& args) {
	Options o;
	std::map<std::string, std::function<void(const std::string&)>> valued;
	std::map<std::string, std::function<void()>> flags;
	auto str = [&](const char* n, std::string& d) { valued[n] = [&d](const std::string& v) { d = v; }; };
	auto lng = [&](const char* n, long& d, bool* given = nullptr) {
		valued[n] = [n, &d, given](const std::string& v) {
			d = toLong(n, v);
			if (given) *given = true;
		};
	};
	auto dbl = [&](const char* n, double& d) { valued[n] = [n, &d](const std::string& v) { d = toDouble(n, v); }; };
	str("--dataset", o.dataset);
	str("--output", o.output);
	str("-o", o.output);
	str("--checkpoint-dir", o.checkpointDir);
	str("--resume", o.resume);
	str("--log-csv", o.logCsv);
	str("--modeled-by", o.modeledBy);
	str("--loss", o.loss);
	lng("--epochs", o.epochs);
	lng("--restart-period", o.restartPeriod);
	lng("--restart-mult", o.restartMult);
	lng("--restart-max-period", o.restartMaxPeriod, &o.restartMaxGiven);
	dbl("--restart-decay", o.restartDecay);
	lng("--stale-cycles", o.staleCycles, &o.staleCyclesGiven);
	lng("--stale-epochs", o.staleEpochs, &o.staleEpochsGiven);
	dbl("--plateau-gain", o.plateauGain);
	lng("--plateau-window", o.plateauWindow);
	lng("--plateau-arm-epoch", o.plateauArmEpoch);
	dbl("--plateau-arm-lr", o.plateauArmLr);
	lng("--batch-size", o.batchSize);
	dbl("--lr", o.lr);
	dbl("--film-lr-mult", o.filmLrMult);
	lng("--crop-len", o.cropLen);
	lng("--steps-per-epoch", o.stepsPerEpoch);
	lng("--repeats", o.repeats, &o.repeatsGiven);
	dbl("--holdout-frac", o.holdoutFrac);
	dbl("--val-split", o.valSplit);
	dbl("--restart-lr-floor", o.restartLrFloor);
	lng("--val-passes", o.valPasses);
	dbl("--pre-emph", o.preEmph);
	dbl("--esr-floor", o.esrFloor);
	dbl("--mrstft-weight", o.mrstftWeight);
	lng("--seed", o.seed);
	dbl("--clip-norm", o.clipNorm);
	lng("--threads", o.threads);
	valued["--device"] = [&o](const std::string& v) {
		if (v != "cpu" && v != "auto" && v != "vulkan")
			throw std::runtime_error("--device " + v + ": use cpu, auto or vulkan");
		o.device = v == "auto" ? "cpu" : v;
	};
	valued["--gpu-precision"] = [&o](const std::string& v) {
		if (v != "fp32" && v != "fp16") throw std::runtime_error("--gpu-precision " + v + ": use fp32 or fp16");
		o.gpuPrecision = v;
	};
	valued["--amp"] = [](const std::string& v) {
		if (v != "off") throw std::runtime_error("--amp " + v + ": mixed precision is not implemented");
	};
	valued["--widths"] = [&o](const std::string& v) {
		std::set<int> w;
		for (const auto& s : split(v)) {
			const long n = toLong("--widths", s);
			if (n < 1 || n > MAX_CHANNELS)
				throw std::runtime_error("--widths " + v + ": widths from 1 to " + std::to_string(MAX_CHANNELS));
			w.insert(static_cast<int>(n));
		}
		if (!w.empty()) o.widths.assign(w.begin(), w.end());
		o.widthsGiven = true;
	};
	dbl("--rollback-factor", o.rollbackFactor);
	dbl("--rollback-lr-scale", o.rollbackLrScale);
	lng("--rollback-every", o.rollbackEvery);
	lng("--rollback-patience", o.rollbackPatience);
	lng("--rollback-lr-recover", o.rollbackLrRecover);
	lng("--max-rollbacks", o.maxRollbacks);
	lng("--stress-val-windows", o.stressValWindows);
	lng("--stress-val-combos", o.stressValCombos);
	dbl("--stress-factor", o.stressFactor);
	dbl("--step-skip-factor", o.stepSkipFactor);
	lng("--rollback-spike-steps", o.rollbackSpikeSteps);
	lng("--snapshot-calm-epochs", o.snapshotCalmEpochs);
	lng("--snapshot-keep", o.snapshotKeep);
	lng("--rollback-reset-epochs", o.rollbackResetEpochs);
	dbl("--export-gate-factor", o.exportGateFactor);
	lng("--export-gate-keep", o.exportGateKeep);
	dbl("--best-gate-factor", o.bestGateFactor);
	lng("--best-gate-scan-every", o.bestGateScanEvery);
	lng("--best-gate-max-watch", o.bestGateMaxWatch);
	lng("--best-gate-warmup", o.bestGateWarmup);
	lng("--best-gate-give-up", o.bestGateGiveUp);
	dbl("--best-gate-lr-relax", o.bestGateLrRelax);
	dbl("--gate-energy-floor", o.gateEnergyFloor);
	str("--watch-combos", o.watchCombos);
	str("--focus-combos", o.focusCombos);
	dbl("--focus-fraction", o.focusFraction);
	dbl("--hard-crop-fraction", o.hardCropFraction);
	dbl("--hard-crop-top", o.hardCropTop);
	lng("--hard-crop-every", o.hardCropEvery);
	str("--dump-weights-dir", o.dumpWeightsDir);
	str("--score-weights", o.scoreWeights);
	str("--probe-weights", o.probeWeights);
	str("--probe-layers", o.probeLayers);
	lng("--learn-failures", o.learnFailures);
	dbl("--learn-fraction", o.learnFraction);
	lng("--hard-crop-combos", o.hardCropCombos);
	lng("--cond-hidden", o.condHidden);
	lng("--static-delay", o.staticDelay);
	dbl("--head-scale", o.headScale);
	dbl("--lr-gamma", o.lrGamma);
	str("--init-from", o.initFrom);
	str("--scan", o.scanModel);
	str("--clip", o.scanClip);
	str("--corners", o.scanCorners);
	str("--out", o.scanOut);
	dbl("--chunk-s", o.scanChunkS);
	str("--stat", o.scanStat);
	lng("--corner-group", o.scanGroup); // CPU: corners rendered at a time; Vulkan: examples per submission (also --batch)
	lng("--batch", o.scanGroup);
	str("--loudness-ref", o.loudnessRef);
	valued["--freeze-tiers"] = [&o](const std::string& v) { o.freezeTiers = split(v); };
	valued["--knob-boost"] = [&o](const std::string& v) {
		o.knobBoost.clear();
		for (const auto& s : split(v)) {
			const size_t eq = s.find('=');
			if (eq == std::string::npos) throw std::runtime_error("--knob-boost: bad entry '" + s + "' (want NAME=mult)");
			std::string name = s.substr(0, eq), mult = s.substr(eq + 1);
			name.erase(name.find_last_not_of(" \t") + 1);
			mult.erase(0, mult.find_first_not_of(" \t"));
			const double m = toDouble("--knob-boost", mult);
			bool seen = false;
			for (auto& k : o.knobBoost)
				if (k.first == name) {
					k.second = m;
					seen = true;
				}
			if (!seen) o.knobBoost.emplace_back(name, m);
		}
	};
	valued["--progress"] = [&o](const std::string& v) {
		if (v != "json" && v != "text") throw std::runtime_error("--progress " + v + ": use json or text");
		o.progressJson = v == "json";
	};
	flags["--static"] = [&] { o.staticMode = true; };
	flags["--no-dc-block"] = [&] { o.scanDcBlock = false; };
	flags["--per-tier-clip"] = [&] { o.perTierClip = true; };
	flags["--skip-nonfinite-grad"] = [&] { o.skipNonfiniteGrad = true; };
	flags["--trace-weights"] = [&] { o.traceWeights = true; };
	flags["--spectral-norm"] = [&] { o.spectralNorm = true; };
	flags["--fixed-val-windows"] = [&] { o.fixedValWindows = true; };
	flags["--grid-sampling"] = [&] { o.gridSampling = true; };
	flags["--cycle-checkpoints"] = [&] { o.cycleCheckpoints = true; };
	flags["--no-cycle-checkpoints"] = [&] { o.cycleCheckpoints = false; };
	flags["--mmap"] = [&] { o.mmap = true; };
	flags["--no-mmap"] = [&] { o.mmap = false; };
	flags["--skip-param-sensitivity"] = [&] { o.skipParamSensitivity = true; };
	flags["--skip-per-combo-esr"] = [&] { o.skipPerComboEsr = true; };
	flags["--help"] = flags["-h"] = [&] { o.help = true; };

	std::set<std::string> seen;
	for (size_t i = 0; i < args.size(); i++) {
		std::string name = args[i], value;
		bool inlineValue = false;
		if (name.rfind("--", 0) == 0) {
			const size_t eq = name.find('=');
			if (eq != std::string::npos) {
				value = name.substr(eq + 1);
				name.resize(eq);
				inlineValue = true;
			}
		}
		seen.insert(name);
		if (name == "--gamma-bound" || name == "--beta-bound" || name == "--act-bound")
			throw std::runtime_error(name + " was removed (2026-12-13, as in param_train.py): the FiLM and activation "
			                                "bounds showed no effect on ESR or the strict gate, and export schema 4 is gone");
		if (UNSUPPORTED.count(name))
			throw std::runtime_error(name + " is a param_train.py option that this trainer does not implement "
			                                "(see README.md)");
		if (const auto f = flags.find(name); f != flags.end()) {
			if (inlineValue) throw std::runtime_error(name + " takes no value");
			f->second();
		} else if (const auto v = valued.find(name); v != valued.end()) {
			if (!inlineValue) {
				if (++i >= args.size()) throw std::runtime_error(name + " needs a value");
				value = args[i];
			}
			v->second(value);
		} else {
			throw std::runtime_error("unknown option: " + args[i]);
		}
	}
	if (o.help) return o;
	auto require = [](bool ok, const char* what) {
		if (!ok) throw std::runtime_error(what);
	};
	if (!o.scanModel.empty()) {
		// --scan is a different job: no dataset, no training; the training options are not read
		require(!o.scanClip.empty(), "--scan needs --clip CLIP.wav");
		require(!o.scanCorners.empty(), "--scan needs --corners CORNERS.csv");
		require(!o.scanOut.empty(), "--scan needs --out PEAKS.npy");
		require(o.scanChunkS > 0, "--chunk-s must be positive");
		require(o.scanStat == "peak" || o.scanStat == "rms", "--stat is peak or rms");
		require(o.device == "cpu" || o.device == "vulkan", "--device is cpu or vulkan");
		require(o.dataset.empty(), "--scan takes no --dataset");
		return o;
	}
	require(!o.scanClip.empty() + !o.scanCorners.empty() + !o.scanOut.empty() == 0, "--clip, --corners and --out belong to --scan");
	require(!o.dataset.empty(), "--dataset is required");
	if (o.staticMode) {
		if (!o.widthsGiven) o.widths = {3, 8};
		// measured on a static capture against the official trainer (3 seeds each): a constant output scale of 0.01 is
		// what closes the gap at width 3; the other values were the best of the ones tried
		if (!seen.count("--lr")) o.lr = 4e-3;
		if (!seen.count("--film-lr-mult")) o.filmLrMult = 1.0;
		if (!seen.count("--pre-emph")) o.preEmph = 0;
		if (!seen.count("--head-scale")) o.headScale = 0.01;
		if (o.condHidden < 0) o.condHidden = 0; // static has no knobs, so the encoder is always off
		require(o.condHidden == 0 && !o.spectralNorm && o.knobBoost.empty(),
		        "--static has no knobs: --cond-hidden, --spectral-norm and --knob-boost do not apply");
	} else {
		require(o.staticDelay == 0, "--static-delay needs --static");
	}
	require(!o.output.empty(), "--output is required");
	require(o.loss == "esr" || o.loss == "mse", "--loss must be esr or mse");
	require(o.epochs >= 0, "--epochs must be >= 0");
	require(o.restartPeriod >= 1 && o.restartMult >= 1, "--restart-period and --restart-mult must be >= 1");
	require(!o.restartMaxGiven || o.restartMaxPeriod >= 0, "--restart-max-period must be >= 0");
	require(o.batchSize >= 1 && o.stepsPerEpoch >= 1 && o.valPasses >= 1,
	        "--batch-size, --steps-per-epoch and --val-passes must be >= 1");
	require(o.cropLen >= 2048, "--crop-len must be >= 2048 (the largest STFT size)");
	require(!o.repeatsGiven || o.repeats >= 1, "--repeats must be >= 1");
	require(o.valSplit >= 0 && o.valSplit < 1 && o.holdoutFrac >= 0 && o.holdoutFrac < 1,
	        "--val-split and --holdout-frac must be in [0, 1)");
	require(o.preEmph >= 0 && o.mrstftWeight >= 0 && o.esrFloor >= 0,
	        "--pre-emph, --mrstft-weight and --esr-floor must be >= 0");
	require(o.seed >= 0 && o.seed <= 0xffffffffL, "--seed must be in [0, 2^32)");
	require(o.threads >= 0, "--threads must be >= 0");
	require(o.headScale >= 0 && o.lrGamma >= 0 && o.lrGamma <= 1, "--head-scale must be >= 0 and --lr-gamma in [0, 1]");
	require(o.condHidden >= -1 && o.condHidden <= 1024, "--cond-hidden must be -1 (auto), 0 (off) or 1..1024");
	require(o.initFrom.empty() || o.resume.empty(),
	        "--init-from and --resume are mutually exclusive: one starts a new run from old weights, the other continues one");
	const auto labels = o.tierLabels();
	size_t frozen = 0;
	for (const auto& t : o.freezeTiers) {
		bool known = false;
		for (const auto& l : labels) known |= l == t;
		if (!known) {
			std::string all;
			for (const auto& l : labels) all += (all.empty() ? "" : ", ") + l;
			throw std::runtime_error("--freeze-tiers: unknown tier '" + t + "' -- this model's tiers are " + all);
		}
	}
	for (const auto& l : labels)
		for (const auto& t : o.freezeTiers)
			if (l == t) {
				frozen++;
				break;
			}
	require(frozen < labels.size(), "--freeze-tiers names every tier: nothing left to train");
	return o;
}

Json Options::toJson() const {
	Json j = Json::object();
	j.set("dataset", dataset).set("output", output).set("epochs", epochs).set("restart_period", restartPeriod);
	j.set("restart_mult", restartMult).set("restart_max_period", restartMaxPeriod).set("restart_decay", restartDecay);
	j.set("stale_cycles", staleCycles).set("stale_epochs", staleEpochs).set("batch_size", batchSize).set("lr", lr);
	j.set("film_lr_mult", filmLrMult).set("crop_len", cropLen).set("steps_per_epoch", stepsPerEpoch);
	j.set("repeats", repeats).set("holdout_frac", holdoutFrac).set("val_split", valSplit);
	j.set("restart_lr_floor", restartLrFloor).set("fixed_val_windows", fixedValWindows).set("val_passes", valPasses);
	j.set("loss", loss).set("pre_emph", preEmph).set("esr_floor", esrFloor).set("mrstft_weight", mrstftWeight);
	std::string w, f;
	for (int n : widths) w += (w.empty() ? "" : ",") + std::to_string(n);
	for (const auto& t : freezeTiers) f += (f.empty() ? "" : ",") + t;
	std::string boost;
	for (const auto& k : knobBoost) boost += (boost.empty() ? "" : ",") + k.first + "=" + std::to_string(k.second);
	j.set("seed", seed).set("clip_norm", clipNorm).set("widths", w);
	j.set("head_scale", headScale).set("lr_gamma", lrGamma).set("static", staticMode).set("static_delay", staticDelay);
	j.set("cond_hidden", condHidden).set("per_tier_clip", perTierClip).set("skip_nonfinite_grad", skipNonfiniteGrad).set("spectral_norm", spectralNorm);
	j.set("rollback_factor", rollbackFactor).set("rollback_lr_scale", rollbackLrScale).set("rollback_every", rollbackEvery);
	j.set("rollback_patience", rollbackPatience).set("rollback_lr_recover", rollbackLrRecover);
	j.set("stress_val_windows", stressValWindows).set("stress_val_combos", stressValCombos).set("stress_factor", stressFactor);
	j.set("step_skip_factor", stepSkipFactor).set("rollback_spike_steps", rollbackSpikeSteps);
	j.set("snapshot_calm_epochs", snapshotCalmEpochs).set("snapshot_keep", snapshotKeep)
	 .set("rollback_reset_epochs", rollbackResetEpochs).set("export_gate_factor", exportGateFactor).set("export_gate_keep", exportGateKeep)
	 .set("best_gate_factor", bestGateFactor).set("best_gate_scan_every", bestGateScanEvery).set("best_gate_max_watch", bestGateMaxWatch).set("best_gate_warmup", bestGateWarmup).set("best_gate_give_up", bestGateGiveUp).set("best_gate_lr_relax", bestGateLrRelax).set("gate_energy_floor", gateEnergyFloor).set("focus_combos", focusCombos).set("focus_fraction", focusFraction);
	j.set("hard_crop_fraction", hardCropFraction).set("hard_crop_top", hardCropTop).set("dump_weights_dir", dumpWeightsDir).set("probe_weights", probeWeights).set("probe_layers", probeLayers).set("learn_failures", learnFailures).set("learn_fraction", learnFraction).set("trace_weights", traceWeights).set("hard_crop_every", hardCropEvery).set("hard_crop_combos", hardCropCombos);
	j.set("max_rollbacks", maxRollbacks).set("knob_boost", boost).set("init_from", initFrom).set("freeze_tiers", f);
	return j;
}

std::string usageText() {
	return "usage: pnam-train --dataset DIR --output MODEL.param.nam [options]\n"
	       "\n"
	       "Options follow param_train.py (same names and defaults):\n"
	       "  --epochs N (100; 0 = open-ended SGDR)   --batch-size N (16)      --crop-len N (44100)\n"
	       "  --steps-per-epoch N (50)  --lr (3e-4)   --film-lr-mult (5)       --clip-norm (1.0)\n"
	       "  --restart-period (50)  --restart-mult (2)  --restart-max-period (1200)  --restart-decay (0.97)\n"
	       "  --restart-lr-floor (1e-6)  --stale-cycles  --stale-epochs\n"
	       "  --plateau-gain G (0 = off)  stop when the best val ESR gained < G (e.g. 0.025 = 2.5%) over the last --plateau-window epochs\n"
	       "  --plateau-window N (12% of --epochs, min 20)  --plateau-arm-epoch N (half of --epochs)  --plateau-arm-lr F (0.2: lr/initial must be below F)\n"
	       "  --holdout-frac (0.1)  --val-split (0.05)  --val-passes (4)  --fixed-val-windows  --grid-sampling (static: shuffled non-overlapping crops, as nam-full)  --repeats\n"
	       "  --loss esr|mse  --pre-emph (0.85)  --esr-floor (0.05)  --mrstft-weight (0.1)  --seed (42)\n"
	       "  --checkpoint-dir DIR  --resume CKPT  --log-csv PATH  --[no-]cycle-checkpoints\n"
	       "  --[no-]mmap  --modeled-by NAME\n"
	       "  --widths LIST (8; each 1..32)  --cond-hidden N (auto: 8 for 3+ knobs, else 0)  --spectral-norm  --init-from CKPT  --freeze-tiers LIST\n"
	       "  --knob-boost NAME=mult,...  --per-tier-clip  --skip-nonfinite-grad\n"
	       "  --dump-weights-dir DIR: write each epoch's weights (before the guard acts) to DIR/epoch_N.bin, raw float32, first tier\n"
	       "  --probe-weights A.bin,B.bin: score the line from A to B and each layer of B swapped into A (and back), then exit\n"
	       "  --learn-failures N (0=off)  --learn-fraction F (0.1): when validation diverges, keep its N worst crops (combination and\n"
	       "    window); F of the training crops are then drawn from them, and their ESR is checked every epoch like the stress windows\n"
	       "  --probe-layers 1,4,18: with --probe-weights, instead score those layers together and each of their tensors alone,\n"
	       "    in both directions, then list the validation crops B fails\n"
	       "  --trace-weights: per epoch, write the weight norms (total, per layer: conv, mix, 1x1, FiLM; encoder, head), the\n"
	       "    largest |weight| and the distance moved since the last epoch to <log-csv stem>_weights.csv\n"
	       "  --rollback-factor (0=off) --rollback-lr-scale (0.5) --rollback-every (25) --rollback-patience (1)\n"
	       "  --rollback-lr-recover (0)  --max-rollbacks (5)  --skip-param-sensitivity  --skip-per-combo-esr\n"
	       "  --stress-val-windows N (0=off)  --stress-val-combos M (32)  --stress-factor (5): also validate on the N loudest\n"
	       "    input windows (chosen from the data) of M combos; a non-finite or >factor x best stress ESR blocks new bests and\n"
	       "    snapshots and counts as divergence for the rollback guard (log: <log-csv stem>_stress.csv)\n"
	       "  --step-skip-factor K (0=off): skip an update whose loss is above K x the running median of recent steps\n"
	       "  --rollback-spike-steps N (0=off): an epoch with >= N such spiked steps counts as diverged (needs the factor)\n"
	       "  --hard-crop-fraction F (0=off)  --hard-crop-top T (0.05)  --hard-crop-every N (10)  --hard-crop-combos M (16):\n"
	       "    every N epochs score a grid of training windows by the model's own ESR on M combinations, and start F of the\n"
	       "    training crops inside the worst T of them (hard-example mining; nothing is assumed about the excitation)\n"
	       "  --score-weights A.bin,B.bin,...: per-combination ESR of each raw weight file (from --dump-weights-dir), then exit\n"
	       "  --focus-combos I,J,.. --focus-fraction F (0): F of the training crops come from those combinations (fine-tune a few bad ones)\n"
	       "  --gate-energy-floor G (0): the best and export gates floor each combination's target energy at G x the median (0.01: a combination 20 dB quieter than the median counts as if it were 20 dB quieter, no less)\n"
	       "  --best-gate-factor F (0) --best-gate-scan-every N (0) --best-gate-max-watch M (64) --best-gate-warmup E (0: refuse nothing up to epoch E) --best-gate-lr-relax K (0: the factor is x (1 + K x lr / initial lr), so it tightens as the learning rate decays) --best-gate-give-up N (0: after N epochs in a row of refusals accept bests again, with a warning, until the watched combinations pass) --watch-combos I,J,..: a new best must keep every watched\n"
	       "    combination (rendered over the whole signal) within F x its validation ESR; every N epochs all combinations are scanned and those beyond F x the median are watched\n"
	       "  --rollback-reset-epochs N (0): the rollback budget is the rollbacks since the last N healthy epochs, not the run total\n"
	       "  --export-gate-factor F (0) --export-gate-keep K (8): export the newest of the last K bests whose per-combination ESR has none above F x the median\n"
	       "  --snapshot-calm-epochs N (0)  --snapshot-keep K (1): snapshot only after N spike-free epochs; keep K, and a repeat\n"
	       "    divergence steps back to the next older one\n"
	       "  --device cpu|auto|vulkan (vulkan: build with -DPNAM_GPU=ON)  --amp off  (only these values)\n"
	       "  --gpu-precision fp32|fp16 (fp32; with --device vulkan only: fp16 keeps the training steps' activations and\n"
	       "    gradients in half precision, about 25% faster; even widths only, validation stays fp32)\n"
	       "Static (single-setting) model:\n"
	       "  --scan MODEL.param.nam --clip CLIP.wav --corners CORNERS.csv --out PEAKS.npy [--chunk-s 5] [--stat peak|rms] [--corner-group N] [--batch N] [--device cpu|vulkan] [--no-dc-block]\n"
	       "      forward only: raw output peaks of every (corner, window) of the clip, one continuous render per corner through a 20 Hz DC blocker\n"
	       "      (the product's); see scan.h for the files\n"
	       "  --static   --dataset DIR holds input.wav (or sweep.wav) and target.wav, optional config.json (name, gear_*);\n"
	       "             trains with no knobs; one width writes a plain WaveNet .nam, several (default 3,8) a\n"
	       "             SlimmableContainer of WaveNets, with the FiLM constants folded into the weights\n"
	       "  --static-delay N   samples the target lags the input (negative: leads)\n"
	       "             static defaults: --lr 4e-3 --film-lr-mult 1 --pre-emph 0 --head-scale 0.01 (0 = learned scale)\n"
	       "  --head-scale X   constant output scale; --lr-gamma G   exponential lr decay per epoch instead of cosine\n"
	       "Own:\n"
	       "  --progress json   also write progress to stdout, one JSON object per line\n"
	       "  to stop early: touch CHECKPOINT_DIR/STOP, Ctrl-C or SIGTERM (finishes the epoch, keeps the best; twice kills)\n"
	       "  --threads N   worker threads (default: all logical CPUs)\n"
	       "  --version     print the version and commit\n";
}

} // namespace pnam
