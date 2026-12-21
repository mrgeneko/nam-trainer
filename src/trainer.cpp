// SPDX-License-Identifier: MIT
// The training run of param_train.py: split, sampling, epochs, validation, best tracking, schedule, checkpoints,
// export. The order of operations follows param_train.main(), including the order of random draws.
#include "trainer.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <future>
#include <atomic>
#include <chrono>
#include <deque>
#include <random>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>

#include "checkpoint.h"
#include "profile.h"
#include "audio_io.h"
#include "dataset.h"
#include "engine.h"
#include "export.h"
#include "guard.h"
#include "init.h"
#include "report.h"
#include "schedule.h"
#include "spectral.h"

namespace pnam {

namespace {

std::atomic<bool> stopRequested{false};
namespace fs = std::filesystem;

constexpr double INF = std::numeric_limits<double>::infinity();

std::string format(const char* f, double v) {
	char b[64];
	std::snprintf(b, sizeof b, f, v);
	return b;
}

bool shouldStop(const std::string& ckptDir) {
	if (stopRequested) return true;
	if (!ckptDir.empty()) {
		const fs::path p = fs::path(ckptDir) / "STOP";
		std::error_code ec;
		if (fs::exists(p, ec)) {
			fs::remove(p, ec);
			std::fprintf(stderr, "[stop] STOP file found -- finishing up and exiting.\n");
			return true;
		}
	}
	return false;
}

// why two capture chains are incomparable, or "" if they agree ("unknown" matches anything)
std::string chainMismatch(const Json& a, const Json& b) {
	auto unknown = [](const Json& j) { return j.type == Json::String && j.str == "unknown"; };
	auto present = [](const Json& j) {
		return !(j.isNull() || (j.type == Json::Object && j.members.empty()) || (j.type == Json::Bool && !j.boolean));
	};
	if (unknown(a) || unknown(b)) return "";
	if (present(a) != present(b)) return "one dataset has a capture chain, the other does not";
	if (!present(a)) return "";
	for (const char* k : {"corner_hz", "order"}) {
		const Json *x = a.find(k), *y = b.find(k);
		const std::string sx = x ? x->dump() : "null", sy = y ? y->dump() : "null";
		if ((x && y) ? x->asNumber() != y->asNumber() : sx != sy) return std::string(k) + " differs: " + sx + " vs " + sy;
	}
	return "";
}

// --progress json: one object per line on stdout, flushed; a non-finite number is written as null
Json num(double v) { return std::isfinite(v) ? Json(v) : Json(); }

Json nums(const std::vector<double>& v) {
	Json a = Json::array();
	for (double x : v) a.push(num(x));
	return a;
}

Json event(const char* name) {
	Json j = Json::object();
	j.set("event", name);
	return j;
}

struct Run {
	Options opt;
	std::unique_ptr<Dataset> ds;
	std::unique_ptr<Engine> engine;
	std::vector<Layout> layouts;
	TorchRng torch;
	NumpyRng numpy;
	LossConfig loss;
	Weights model;
	AdamW adam;
	Schedule sched;
	std::vector<long> trainIdx, valIdx;
	std::unique_ptr<FixedWindows> windows;
	// per tier, ascending width; the last one is "full"
	std::vector<std::string> labels, wlabel;
	int nt = 0, full = 0;
	std::vector<char> frozen;
	std::vector<Spectral> spectral;
	std::vector<double> bestEsr;
	std::vector<Weights> bestState; // the weights every tier ran on at tier i's best epoch
	double gateLrRatio = 1;     // the learning rate now over the initial one, for --best-gate-lr-relax
	double gateMinDenCache = -1;  // --gate-energy-floor x the median target energy (computed once)
	double gateMinDen() {
		if (opt.gateEnergyFloor <= 0) return 0;
		if (gateMinDenCache < 0) {
			std::vector<double> e = targetEnergies(*ds);
			std::sort(e.begin(), e.end());
			gateMinDenCache = opt.gateEnergyFloor * e[e.size() / 2];
		}
		return gateMinDenCache;
	}
	long gateRefusals = 0;       // consecutive epochs the best gate refused a new best
	bool gateLifted = false;    // the gate gave up (--best-gate-give-up); cleared when the watched combinations pass again
	std::deque<std::pair<long, Weights>> fullBests; // the last --export-gate-keep new bests of the full tier (epoch, weights), for the export gate
	DivergenceGuard guard;
	long skippedSteps = 0;
	struct Snapshot {
		long epoch = -1;
		Weights model;
		AdamW adam;
		std::vector<Spectral> spectral;
	};
	std::deque<Snapshot> snapshots; // oldest first; at most --snapshot-keep
	long lastRestored = -1;         // epoch of the snapshot the last rollback restored
	// stability extras: stress validation, step guard
	std::vector<std::vector<Crop>> stressPlan;
	std::vector<double> stressBest;
	std::deque<double> recentLoss;  // losses of the last accepted steps, for the running median
	long epochSpikes = 0, calmStreak = 0;
	double epochMaxLoss = 0;
	long spikedTotal = 0;
	bool stressOn() const { return !stressPlan.empty(); }
	std::vector<Crop> learned;
	std::vector<long> learnedEpoch;    // epoch each pinned crop was added
	std::vector<double> learnedEsr;    // its ESR then
	std::vector<double> learnedBest, learnedLast;
	std::ofstream eventLog;
	std::string learnedPath;
	// guard_events.csv: one row per guard decision, so what the guard did and why can be checked afterwards. The ESR columns
	// are the first tier's; a missing value is empty.
	void logEvent(long epoch, const std::string& kind, const std::vector<double>& esr, const std::vector<double>& stress,
	              long restored, const std::string& detail) {
		if (!eventLog.is_open()) return;
		auto f = [](const std::vector<double>& v, size_t i) { return i < v.size() ? format("%.6g", v[i]) : std::string(); };
		std::string d = detail;
		for (char& c : d)
			if (c == ',' || c == '\n' || c == '\r') c = ';';
		eventLog << epoch << ',' << kind << ',' << f(esr, 0) << ',' << f(bestEsr, 0) << ',' << f(stress, 0) << ',' << f(stressBest, 0) << ','
		         << f(learnedLast, 0) << ',' << f(learnedBest, 0) << ',' << epochSpikes << ',' << (restored >= 0 ? std::to_string(restored) : "")
		         << ',' << guard.rollbacks << ',' << guard.maxRollbacks << ',' << (guard.canRollback() ? 1 : 0) << ',' << learned.size()
		         << ',' << d << "\r\n";
		eventLog.flush();
	}
	void writeLearned() {
		if (learnedPath.empty()) return;
		std::ofstream f(learnedPath, std::ios::binary | std::ios::trunc);
		f << "added_epoch,combo,start,seconds,esr_when_added";
		for (const auto& n : ds->paramNames) f << ',' << n;
		f << "\r\n";
		for (size_t k = 0; k < learned.size(); k++) {
			f << learnedEpoch[k] << ',' << learned[k].combo << ',' << learned[k].start << ',' << format("%.3f", learned[k].start / 48000.0)
			  << ',' << format("%.6g", learnedEsr[k]);
			for (double v : ds->knobValues(learned[k].combo)) f << ',' << format("%.4f", v);
			f << "\r\n";
		}
	}
	// ESR of the pinned failing crops (one batch), per tier; the first healthy evaluation after they are added sets the
	// baseline, and later ones more than stressFactor x that are unhealthy
	std::vector<int> learnedCheck(bool& nonfinite) {
		std::vector<int> bad;
		if (learned.empty()) return bad;
		Batch vb = makeBatch(learned.data(), static_cast<int>(learned.size()));
		vb.meanEnergy = meanTargetEnergy(vb, loss);
		const EvalResult r = engine->evaluate(effective(), vb, loss);
		learnedLast.assign(r.esr.begin(), r.esr.begin() + nt);
		for (int i = 0; i < nt; i++) {
			if (!std::isfinite(r.esr[i])) { bad.push_back(i); nonfinite = true; }
			else if (std::isfinite(learnedBest[i]) && r.esr[i] > opt.stressFactor * learnedBest[i]) bad.push_back(i);
			else learnedBest[i] = std::min(learnedBest[i], r.esr[i]);
		}
		return bad;
	}
	Json captureChain;

	void emit(const Json& j) const {
		if (!opt.progressJson) return;
		std::printf("%s\n", j.dump().c_str());
		std::fflush(stdout);
	}

	// the weights the model runs on (spectral norm applied)
	Weights effective() const {
		Weights w;
		for (int i = 0; i < nt; i++) w.push_back(spectral[i].apply(layouts[i], model[i]));
		return w;
	}

	Batch emptyBatch(int B) const {
		Batch b;
		b.B = B;
		b.T = ds->cropLen();
		b.lead = ds->lead();
		b.audio.assign(static_cast<size_t>(B) * (b.lead + b.T), 0.f);
		b.target.assign(static_cast<size_t>(B) * b.T, 0.f);
		b.knobs.assign(static_cast<size_t>(B) * ds->numParams(), 0.f);
		return b;
	}

	Batch makeBatch(const Crop* crops, int n) const {
		Batch b = emptyBatch(n);
		for (int e = 0; e < n; e++) ds->fill(b, e, crops[e].combo, crops[e].start);
		return b;
	}

	// gradient hook of --knob-boost: the knob's column in every FiLM weight
	void boost(std::vector<std::vector<float>>& grad) const {
		for (const auto& [name, mult] : opt.knobBoost) {
			const auto it = std::find(ds->paramNames.begin(), ds->paramNames.end(), name);
			const size_t col = it - ds->paramNames.begin();
			for (int i = 0; i < nt; i++)
				for (int l = 0; l < NL; l++)
					for (int r = 0; r < 2 * layouts[i].C; r++)
						grad[i][layouts[i].l[l].film + static_cast<size_t>(r) * layouts[i].D + col] *=
						    static_cast<float>(mult);
		}
	}

	double trainEpoch(long epoch) {
		const long steps = opt.stepsPerEpoch;
		const int B = static_cast<int>(opt.batchSize);
		epochSpikes = 0;
		epochMaxLoss = 0;
		const auto plan = planTrainEpoch(*ds, trainIdx, steps * B, torch, numpy, opt.gridSampling);
		std::vector<std::vector<float>> grad;
		double total = 0, window = 0;
		long windowStart = 0;
		// the next step's batch is cut from the dataset (page faults of a memory-mapped one too) on another thread while
		// this step runs
		auto prefetch = [&](long step) {
			return std::async(std::launch::async, [&, step] {
				Batch b = makeBatch(&plan[step * B], B);
				b.meanEnergy = meanTargetEnergy(b, loss);
				return b;
			});
		};
		std::future<Batch> next;
		if (steps > 0) next = prefetch(0);
		for (long step = 0; step < steps; step++) {
			const Batch batch = next.get();
			if (step + 1 < steps) next = prefetch(step + 1);
			double l;
			if (opt.spectralNorm) {
				for (int i = 0; i < nt; i++)
					if (spectral[i].on()) spectral[i].iterate(layouts[i], model[i]);
				l = engine->step(effective(), batch, loss, grad, frozen);
				for (int i = 0; i < nt; i++) spectral[i].chain(layouts[i], model[i], grad[i]);
			} else {
				l = engine->step(model, batch, loss, grad, frozen);
			}
			if (!std::isfinite(l) || l > epochMaxLoss) epochMaxLoss = std::isfinite(l) ? l : INF;
			if (opt.stepSkipFactor > 0) {
				bool spiked = !std::isfinite(l);
				if (!spiked && recentLoss.size() >= 20) {
					std::vector<double> v(recentLoss.begin(), recentLoss.end());
					std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
					spiked = l > opt.stepSkipFactor * v[v.size() / 2];
				}
				if (spiked) {
					epochSpikes++;
					spikedTotal++;
					std::fprintf(stderr, "  [guard] epoch %ld step %ld: loss %.4g is above %gx the running median; update skipped\n",
					             epoch, step + 1, l, opt.stepSkipFactor);
					logEvent(epoch, "step_skipped", {}, {}, -1, "step " + std::to_string(step + 1) + " loss " + format("%.4g", l));
					continue;
				}
				recentLoss.push_back(l);
				if (recentLoss.size() > 200) recentLoss.pop_front();
			}
			boost(grad);
			if (opt.clipNorm > 0 || opt.skipNonfiniteGrad) {
				const auto norms = clipGradNorm(grad, layouts, opt.clipNorm > 0 ? opt.clipNorm : INF, opt.perTierClip, frozen);
				if (opt.skipNonfiniteGrad &&
				    !std::all_of(norms.begin(), norms.end(), [](double n) { return std::isfinite(n); })) {
					skippedSteps++;
					continue; // the step is dropped and its loss is not counted
				}
			}
			{
				prof::Scope profAdam(&prof::phaseNs[prof::ADAM]);
				adam.step(model, grad, layouts, frozen);
			}
			total += l;
			window += l;
			if ((step + 1) % 10 == 0) {
				std::fprintf(stderr, "  [%3ld/%ld] step %ld/%ld  loss=%.6f\n", epoch, opt.epochs, step + 1, steps,
				             window / (step + 1 - windowStart));
				emit(event("step").set("epoch", epoch).set("step", step + 1).set("loss", num(window / (step + 1 - windowStart))));
				window = 0;
				windowStart = step + 1;
			}
		}
		return total / steps;
	}

	// DivergenceGuard's part of the epoch, run after the validation and the scheduler step. `stressBad` are the tiers whose
	// stress ESR is unhealthy (`stressNonfinite`: one is not finite); `spikeBad`: too many spiked steps this epoch.
	void guardEpoch(long epoch, const std::vector<double>& esr, const std::vector<double>& stress,
	                const std::vector<int>& stressBad, bool stressNonfinite, bool spikeBad) {
		std::vector<int> bad;
		const bool trigger = guard.shouldRollback(esr, bestEsr, bad, stressBad, stressNonfinite, spikeBad);
		std::string names; // as Python prints the list of labels
		for (int i : bad) names += (names.empty() ? "['" : ", '") + labels[i] + "'";
		names += "]";
		std::string why;
		for (int i : bad) {
			if (!std::isfinite(esr[i]) || (std::isfinite(bestEsr[i]) && esr[i] > guard.factor * bestEsr[i]))
				why += (why.empty() ? "" : ", ") + labels[i] + " val ESR " + format("%.4g", esr[i]) + " vs best " +
				       format("%.4g", bestEsr[i]);
			if (std::find(stressBad.begin(), stressBad.end(), i) != stressBad.end())
				why += (why.empty() ? "" : ", ") + labels[i] + " stress ESR " + format("%.4g", stress[i]) + " vs best " +
				       format("%.4g", stressBest[i]);
		}
		if (spikeBad)
			why += (why.empty() ? "" : ", ") + std::to_string(epochSpikes) + " spiked steps";
		if (!guard.diverged(esr, bestEsr).empty()) {
			logEvent(epoch, "diverged", esr, stress, -1, why.empty() ? "validation beyond the factor of best" : why);
			const auto worst = diagnoseValidation(epoch);
			if (opt.learnFailures > 0 && !worst.empty()) {
				size_t added = 0;
				for (const auto& [c, e] : worst) {
					bool have = false;
					for (const Crop& l : learned) have = have || (l.combo == c.combo && std::labs(l.start - c.start) < ds->cropLen() / 8);
					if (!have) { learned.push_back(c); learnedEpoch.push_back(epoch); learnedEsr.push_back(e); added++; }
				}
				while (static_cast<long>(learned.size()) > opt.learnFailures) {
					learned.erase(learned.begin());
					learnedEpoch.erase(learnedEpoch.begin());
					learnedEsr.erase(learnedEsr.begin());
				}
				if (added) {
					ds->setPinned(learned, opt.learnFraction);
					learnedBest.assign(nt, std::numeric_limits<double>::infinity());
					std::fprintf(stderr, "  [learn] %zu new failing crop(s); %zu pinned: %.0f%% of the training crops now start there, and their ESR is checked each epoch\n",
					             added, learned.size(), opt.learnFraction * 100);
					writeLearned();
					logEvent(epoch, "learn", esr, stress, -1, std::to_string(added) + " new crops; worst combo " + std::to_string(worst[0].first.combo) + " start " + std::to_string(worst[0].first.start) + " ESR " + format("%.4g", worst[0].second) + "; " + std::to_string(learned.size()) + " pinned, " + format("%.0f", opt.learnFraction * 100) + "% of training crops");
				}
			}
		}
		if (trigger && guard.canRollback() && !snapshots.empty()) {
			if (snapshots.size() > 1 && snapshots.back().epoch == lastRestored) {
				std::fprintf(stderr, "  [rollback] the epoch-%ld snapshot diverged again; stepping back to epoch %ld\n",
				             lastRestored, snapshots[snapshots.size() - 2].epoch);
				logEvent(epoch, "step_back", esr, stress, snapshots[snapshots.size() - 2].epoch, "snapshot " + std::to_string(lastRestored) + " diverged again");
				snapshots.pop_back();
			}
			const Snapshot& snap = snapshots.back();
			const long back = snap.epoch;
			model = snap.model;
			adam = snap.adam;
			spectral = snap.spectral;
			lastRestored = back;
			guard.snapEpoch = back;
			guard.rolledBack();
			calmStreak = 0;
			recentLoss.clear();
			for (double& lr : adam.lr) lr *= guard.lrScale;
			std::fprintf(stderr, "  [rollback %ld/%ld] epoch %ld: %s; restored the epoch-%ld weights, lr x%g\n",
			             guard.used(), guard.maxRollbacks, epoch, why.c_str(), back, guard.lrScale);
			logEvent(epoch, guard.used() >= guard.maxRollbacks ? "rollback_last" : "rollback", esr, stress, back,
			         why + "; lr x" + format("%g", guard.lrScale) + "; " + std::to_string(snapshots.size()) + " snapshot(s) held");
		} else if (trigger) {
			logEvent(epoch, guard.used() >= guard.maxRollbacks ? "no_rollback_left" : "no_snapshot", esr, stress, -1,
			         (stressBad.empty() && !spikeBad ? names : why) + "; training continues without the guard acting");
			std::fprintf(stderr, "  [rollback] epoch %ld: %s diverged but no rollback is left (snapshot %s, used %ld/%ld)\n",
			             epoch, (stressBad.empty() && !spikeBad ? names : why).c_str(), guard.snapEpoch >= 0 ? "True" : "False",
			             guard.used(), guard.maxRollbacks);
		} else if (!bad.empty() || spikeBad) {
			std::fprintf(stderr, "  [rollback] epoch %ld: %s beyond %gx best (%ld/%ld epochs); waiting\n", epoch,
			             (stressBad.empty() && !spikeBad ? names : why).c_str(), guard.factor, guard.badStreak, guard.patience);
		} else {
			guard.calmEpoch();
			if (guard.wantSnapshot(epoch, esr, bestEsr, calmStreak >= opt.snapshotCalmEpochs)) {
				snapshots.push_back({epoch, model, adam, spectral});
				logEvent(epoch, "snapshot", esr, stress, epoch, std::to_string(snapshots.size()) + " held");
				while (static_cast<long>(snapshots.size()) > std::max(1L, opt.snapshotKeep)) snapshots.pop_front();
			}
			if (guard.recoverLr()) {
				for (double& lr : adam.lr) lr /= guard.lrScale;
				std::fprintf(stderr, "  [rollback] epoch %ld: %ld clean epochs; learning rate restored by x%g (%ld cut(s) left)\n",
				             epoch, guard.recoverAfter, 1 / guard.lrScale, guard.cuts);
			}
		}
	}

	// After a validation divergence: score every validation crop alone and name the worst ones (combo, knob values, start),
	// so the failing region is known instead of a batch mean. Only for fixed validation windows (random ones would draw from
	// the numpy stream); the RNG streams are put back, so training goes on exactly as without it.
	std::vector<std::pair<Crop, double>> diagnoseValidation(long epoch) {
		if (!fixedWindows() || opt.staticMode) return {};
		const std::string ts = torch.save(), ns = numpy.save();
		const auto plan = planValidation(*ds, valIdx, opt.batchSize, opt.valPasses, windows.get(), torch, numpy);
		torch.load(ts);
		numpy.load(ns);
		struct Hit { double esr; Crop crop; int tier; };
		std::vector<Hit> hits;
		const Weights w = effective();
		// each crop is evaluated alone, then scored as validate() scores it: its squared error over the larger of its own
		// target energy and loss.floor x the mean target energy of the validation batch it belongs to (so a near-silent
		// target does not read as a failure)
		struct One { Crop crop; double energy; std::vector<double> num; };
		for (const auto& batch : plan) {
			std::vector<One> ones;
			double meanE = 0;
			for (const Crop& c : batch) {
				Batch vb = makeBatch(&c, 1);
				vb.meanEnergy = meanTargetEnergy(vb, loss);
				const EvalResult r = engine->evaluate(w, vb, loss);
				ones.push_back({c, r.energy, r.num});
				meanE += r.energy;
			}
			if (ones.empty()) continue;
			meanE /= static_cast<double>(ones.size());
			for (const One& o : ones)
				for (int i = 0; i < nt; i++)
					hits.push_back({o.num[i] / std::max(o.energy, static_cast<double>(loss.floor) * meanE + 1e-12), o.crop, i});
		}
		std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
			const bool fa = std::isfinite(a.esr), fb = std::isfinite(b.esr);
			if (fa != fb) return !fa;
			return a.esr > b.esr;
		});
		std::fprintf(stderr, "  [diagnose] epoch %ld: worst validation crops (of %zu scored one at a time):\n", epoch, hits.size());
		for (size_t k = 0; k < hits.size() && k < 8; k++) {
			std::string knobs;
			const auto v = ds->knobValues(hits[k].crop.combo);
			for (size_t p = 0; p < v.size(); p++)
				knobs += (p ? " " : "") + ds->paramNames[p] + "=" + format("%.3f", v[p]);
			std::fprintf(stderr, "    %s ESR %.4g  combo %ld  start sample %ld  [%s]\n", labels[hits[k].tier].c_str(),
			             hits[k].esr, hits[k].crop.combo, hits[k].crop.start, knobs.c_str());
		}
		std::vector<std::pair<Crop, double>> worst;
		for (const Hit& h : hits) {
			if (static_cast<long>(worst.size()) >= opt.learnFailures) break;
			if (!(!std::isfinite(h.esr) || h.esr > 1.0)) break;
			bool dup = false;
			for (const auto& c : worst) dup = dup || (c.first.combo == h.crop.combo && std::labs(c.first.start - h.crop.start) < ds->cropLen() / 8);
			if (!dup) worst.emplace_back(h.crop, h.esr);
		}
		return worst;
	}

	// --trace-weights: one CSV row per epoch. Per tier: the L2 norm of all weights, the largest |weight|, the distance moved
	// since the previous row, the FiLM share of both, the encoder and head norms, then per layer the norms of conv, mix, 1x1
	// and FiLM. Written after the epoch's guard step, so a rollback shows as the weights jumping back.
	std::vector<std::vector<float>> tracePrev;
	static double l2(const float* p, size_t n) {
		double s = 0;
		for (size_t i = 0; i < n; i++) s += static_cast<double>(p[i]) * p[i];
		return std::sqrt(s);
	}
	void traceHeader(std::ofstream& f) const {
		f << "epoch,rollbacks,lr";
		for (int i = 0; i < nt; i++) {
			const std::string t = wlabel[i];
			f << ",val_esr_" << t << ",norm_" << t << ",maxabs_" << t << ",moved_" << t << ",film_norm_" << t << ",film_moved_" << t
			  << ",enc_norm_" << t << ",head_norm_" << t;
			for (const char* g : {"conv", "mix", "l1", "film"})
				for (int l = 0; l < NL; l++) f << "," << g << l << "_" << t;
		}
		f << "\r\n";
	}
	void traceRow(std::ofstream& f, long epoch, const std::vector<double>& esr, double lr) {
		f << epoch << ',' << guard.rollbacks << ',' << format("%.3e", lr);
		if (tracePrev.size() != static_cast<size_t>(nt)) tracePrev.assign(nt, {});
		for (int i = 0; i < nt; i++) {
			const auto& w = model[i];
			const Layout& L = layouts[i];
			const bool havePrev = tracePrev[i].size() == w.size();
			double mx = 0, moved = 0, filmMoved = 0;
			for (size_t k = 0; k < w.size(); k++) mx = std::max(mx, static_cast<double>(std::fabs(w[k])));
			const auto tens = L.tensors();
			std::vector<char> isFilm(w.size(), 0);
			for (int l = 0; l < NL; l++)
				for (size_t k = 0; k < static_cast<size_t>(2) * L.C * L.D; k++) isFilm[L.l[l].film + k] = 1;
			double filmSq = 0;
			for (size_t k = 0; k < w.size(); k++) {
				if (isFilm[k]) filmSq += static_cast<double>(w[k]) * w[k];
				if (havePrev) {
					const double d = static_cast<double>(w[k]) - tracePrev[i][k];
					moved += d * d;
					if (isFilm[k]) filmMoved += d * d;
				}
			}
			const size_t encN = L.H ? static_cast<size_t>(L.H) * L.P + L.H + static_cast<size_t>(L.H) * L.H + L.H : 0;
			f << ',' << format("%.8g", esr[i]) << ',' << format("%.6g", l2(w.data(), w.size())) << ',' << format("%.6g", mx) << ','
			  << (havePrev ? format("%.6g", std::sqrt(moved)) : std::string()) << ',' << format("%.6g", std::sqrt(filmSq)) << ','
			  << (havePrev ? format("%.6g", std::sqrt(filmMoved)) : std::string()) << ','
			  << format("%.6g", L.H ? l2(&w[L.enc1], encN) : 0.0) << ','
			  << format("%.6g", l2(&w[L.head], static_cast<size_t>(HEAD_KERNEL) * L.C));
			const size_t C = static_cast<size_t>(L.C);
			for (int l = 0; l < NL; l++) f << ',' << format("%.6g", l2(&w[L.l[l].conv], C * C * KERNEL[l]));
			for (int l = 0; l < NL; l++) f << ',' << format("%.6g", l2(&w[L.l[l].mix], C));
			for (int l = 0; l < NL; l++) f << ',' << format("%.6g", l2(&w[L.l[l].l1], C * C));
			for (int l = 0; l < NL; l++) f << ',' << format("%.6g", l2(&w[L.l[l].film], static_cast<size_t>(2) * C * static_cast<size_t>(L.D)));
			tracePrev[i] = w;
		}
		f << "\r\n";
		f.flush();
	}

	// --best-gate-factor: the combinations that ran away so far, kept in view so that no epoch which brings one back becomes the best
	std::vector<long> watch;
	void watchInit() {
		const std::string& s = opt.watchCombos;
		for (size_t p = 0; p < s.size();) {
			const size_t q = s.find(',', p);
			const long c = std::stol(s.substr(p, q == std::string::npos ? q : q - p));
			p = q == std::string::npos ? s.size() : q + 1;
			if (c < 0 || c >= ds->numCombos()) throw std::runtime_error("--watch-combos: no combination " + std::to_string(c));
			if (std::find(watch.begin(), watch.end(), c) == watch.end()) watch.push_back(c);
		}
	}
	// scan every combination with the current weights; watch the ones beyond factor x the median (or non-finite)
	void scanWatch(long epoch, const std::vector<float>& w, const std::vector<double>& esrNow, const std::vector<double>& stress) {
		std::vector<long> all(static_cast<size_t>(ds->numCombos()));
		std::iota(all.begin(), all.end(), 0L);
		const std::vector<double> e = perComboEsr(*engine, full, w, *ds, all, gateMinDen());
		std::vector<double> fin;
		for (double v : e) if (std::isfinite(v)) fin.push_back(v);
		std::sort(fin.begin(), fin.end());
		const double med = fin.empty() ? 0.0 : fin[fin.size() / 2];
		size_t added = 0;
		for (size_t c = 0; c < e.size(); c++)
			if ((!std::isfinite(e[c]) || e[c] > opt.bestGateFactor * med) &&
			    std::find(watch.begin(), watch.end(), static_cast<long>(c)) == watch.end()) {
				watch.push_back(static_cast<long>(c));
				added++;
			}
		while (static_cast<long>(watch.size()) > std::max(1L, opt.bestGateMaxWatch)) watch.erase(watch.begin());
		std::fprintf(stderr, "  [watch] epoch %ld: scanned %zu combinations, median ESR %.4g; %zu new watched, %zu in all\n", epoch, e.size(), med,
		             added, watch.size());
		logEvent(epoch, "watch_scan", esrNow, stress, -1, "median " + format("%.4g", med) + "; " + std::to_string(added) + " added; " + std::to_string(watch.size()) + " watched");
	}
	// true if no watched combination is beyond factor x `valEsr` (or non-finite) with weights w; why names the worst
	bool watchOk(const std::vector<float>& w, double valEsr, std::string& why) {
		const std::vector<double> e = perComboEsr(*engine, full, w, *ds, watch, gateMinDen());
		const double factor = opt.bestGateFactor * (1.0 + opt.bestGateLrRelax * gateLrRatio);
		const double limit = factor * std::max(valEsr, 1e-3);
		long worst = -1;
		double worstEsr = 0;
		for (size_t k = 0; k < e.size(); k++)
			if (!std::isfinite(e[k]) || e[k] > limit) {
				if (worst < 0 || !(e[k] <= worstEsr)) { worst = watch[k]; worstEsr = e[k]; }
			}
		if (worst < 0) return true;
		why = "combination " + std::to_string(worst) + " has ESR " + format("%.4g", worstEsr) + " (limit " + format("%.4g", limit) + ")";
		return false;
	}

	// --score-weights: the end-of-run per-combination ESR check on each listed raw weight file
	void scoreWeights(const std::string& spec) {
		for (size_t p = 0; p < spec.size();) {
			const size_t q = spec.find(',', p);
			const std::string path = spec.substr(p, q == std::string::npos ? q : q - p);
			p = q == std::string::npos ? spec.size() : q + 1;
			std::ifstream f(path, std::ios::binary);
			if (!f) throw std::runtime_error("cannot read " + path);
			std::vector<float> w(model[0].size());
			f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(float)));
			if (!f) throw std::runtime_error(path + ": wrong size for this model");
			std::vector<double> esr = perComboEsr(*engine, 0, w, *ds), fin;
			for (double e : esr) if (std::isfinite(e)) fin.push_back(e);
			std::sort(fin.begin(), fin.end());
			long gt1 = 0, gt10 = 0;
			for (double e : esr) { gt1 += !(e <= 1); gt10 += !(e <= 10); }
			std::printf("%-44s median %.4g  max %.4g  >1: %ld  >10: %ld  non-finite: %zu  (of %zu)\n", path.c_str(),
			            fin.empty() ? 0.0 : fin[fin.size() / 2], fin.empty() ? 0.0 : fin.back(), gt1, gt10, esr.size() - fin.size(), esr.size());
			std::fflush(stdout);
		}
	}

	// --probe-weights: validation and stress ESR along the line A -> B, and with one layer's tensors taken from B (or A)
	void probe(const std::string& spec) {
		const size_t comma = spec.find(',');
		if (comma == std::string::npos) throw std::runtime_error("--probe-weights wants A.bin,B.bin");
		auto read = [&](const std::string& p) {
			std::ifstream f(p, std::ios::binary);
			if (!f) throw std::runtime_error("cannot read " + p);
			std::vector<float> v(model[0].size());
			f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
			if (!f) throw std::runtime_error(p + ": wrong size for this model");
			return v;
		};
		const std::vector<float> A = read(spec.substr(0, comma)), B = read(spec.substr(comma + 1));
		const Layout& L = layouts[0];
		const std::string ts = torch.save(), ns = numpy.save();
		auto score = [&](const std::vector<float>& w, const std::string& label) {
			model[0] = w;
			torch.load(ts);
			numpy.load(ns);
			const auto [vl, esr] = validate();
			const std::vector<double> st = stressOn() ? validateStress() : std::vector<double>(nt, 0.0);
			std::printf("%-26s val ESR %.5g   stress ESR %.5g\n", label.c_str(), esr[0], st[0]);
			std::fflush(stdout);
		};
		if (!opt.probeLayers.empty()) {
			std::vector<int> layers;
			for (size_t p = 0; p < opt.probeLayers.size();) {
				const size_t q = opt.probeLayers.find(',', p);
				layers.push_back(std::stoi(opt.probeLayers.substr(p, q == std::string::npos ? q : q - p)));
				p = q == std::string::npos ? opt.probeLayers.size() : q + 1;
			}
			const auto tn = L.tensors();
			const size_t f0 = L.H ? 5 : 1;
			auto range = [&](int l) { return std::make_pair(tn[f0 + 7 * l].first, tn[f0 + 7 * l + 6].first + tn[f0 + 7 * l + 6].second); };
			auto put = [&](const std::vector<float>& from, std::vector<float> into, size_t lo, size_t hi) {
				for (size_t i = lo; i < hi; i++) into[i] = from[i];
				return into;
			};
			std::string names;
			for (int l : layers) names += (names.empty() ? "" : ",") + std::to_string(l);
			std::vector<float> a2 = A, b2 = B;
			for (int l : layers) {
				a2 = put(B, a2, range(l).first, range(l).second);
				b2 = put(A, b2, range(l).first, range(l).second);
			}
			score(a2, "A with B's layers " + names);
			score(b2, "B with A's layers " + names);
			const char* tname[] = {"conv", "conv bias", "mix", "1x1", "1x1 bias", "film", "film bias"};
			for (int dir = 0; dir < 2; dir++)
				for (int l : layers)
					for (int t = 0; t < 7; t++) {
						const auto& tt = tn[f0 + 7 * l + t];
						score(put(dir ? A : B, dir ? B : A, tt.first, tt.first + tt.second),
						      std::string(dir ? "B with A's " : "A with B's ") + "L" + std::to_string(l) + " " + tname[t]);
					}
			model[0] = B;
			torch.load(ts);
			numpy.load(ns);
			diagnoseValidation(0);
			return;
		}
		std::vector<float> w(A.size());
		for (int k = 0; k <= 10; k++) {
			const float t = static_cast<float>(k) / 10.f;
			for (size_t i = 0; i < w.size(); i++) w[i] = A[i] + t * (B[i] - A[i]);
			score(w, "line t=" + format("%.1f", t));
		}
		// tensors() is the export order: encoder (4 if any), rech, then 7 per layer, then the head
		const auto tens = L.tensors();
		const size_t first = L.H ? 5 : 1;
		auto swap = [&](const std::vector<float>& from, const std::vector<float>& into, size_t lo, size_t hi) {
			std::vector<float> o = into;
			for (size_t i = lo; i < hi; i++) o[i] = from[i];
			return o;
		};
		for (int dir = 0; dir < 2; dir++) {
			const auto& from = dir ? A : B;
			const auto& into = dir ? B : A;
			for (int l = 0; l < NL; l++) {
				const size_t lo = tens[first + 7 * l].first;
				const auto& last = tens[first + 7 * l + 6];
				score(swap(from, into, lo, last.first + last.second), std::string(dir ? "B with A's layer " : "A with B's layer ") + std::to_string(l));
			}
			if (L.H) score(swap(from, into, tens[0].first, tens[3].first + tens[3].second), dir ? "B with A's encoder" : "A with B's encoder");
			score(swap(from, into, tens[first + 7 * NL].first, A.size()), dir ? "B with A's head" : "A with B's head");
		}
	}

	// Hard-example mining: score a grid of training windows by the model's own ESR on a seeded sample of combinations (one
	// batch per window, so the batch ESR is that window's mean over the combinations), then make the worst few percent
	// the hard windows that a share of the training crops start in. A non-finite ESR ranks first.
	void rescoreHardWindows(long epoch) {
		const long hop = std::max(1L, ds->cropLen() / 2);
		const auto starts = ds->candidateStarts(hop);
		if (starts.empty()) return;
		std::vector<long> combos(static_cast<size_t>(ds->numCombos()));
		for (size_t i = 0; i < combos.size(); i++) combos[i] = static_cast<long>(i);
		std::mt19937_64 srng(static_cast<uint64_t>(opt.seed) ^ 0x4a2dULL);
		std::shuffle(combos.begin(), combos.end(), srng);
		combos.resize(static_cast<size_t>(std::min<long>(std::max(1L, opt.hardCropCombos), ds->numCombos())));
		const Weights w = effective();
		// per window: the squared error and target energy summed over the combinations; the ESR floor is taken against the
		// mean energy of all the windows, because a batch holds a single window and a silent one would have no floor at all
		struct Win { long start; std::vector<double> num; double energy; };
		std::vector<Win> wins;
		double meanEnergy = 0;
		for (long s : starts) {
			std::vector<Crop> crops;
			for (long c : combos) crops.push_back({c, s});
			Batch vb = makeBatch(crops.data(), static_cast<int>(crops.size()));
			vb.meanEnergy = meanTargetEnergy(vb, loss);
			const EvalResult r = engine->evaluate(w, vb, loss);
			wins.push_back({s, r.num, r.energy});
			meanEnergy += r.energy;
		}
		meanEnergy /= static_cast<double>(wins.size());
		std::vector<std::pair<double, long>> scored;
		for (const Win& x : wins) {
			double worst = 0;
			for (int i = 0; i < nt; i++) {
				const double e = x.num[i] / std::max(x.energy, static_cast<double>(loss.floor) * meanEnergy + 1e-12);
				worst = std::max(worst, std::isfinite(e) ? e : INF);
			}
			scored.emplace_back(worst, x.start);
		}
		std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		const size_t keep = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(scored.size()) * std::min(1.0, std::max(opt.hardCropTop, 0.0)))));
		std::vector<long> hard;
		for (size_t i = 0; i < keep; i++) hard.push_back(scored[i].second);
		ds->setHardStarts(hard, opt.hardCropFraction);
		std::string where;
		for (size_t i = 0; i < std::min<size_t>(4, keep); i++)
			where += (i ? ", " : "") + std::to_string(scored[i].second) + " (ESR " + format("%.3g", scored[i].first) + ")";
		std::fprintf(stderr, "  [hard] epoch %ld: scored %zu windows on %zu combos; %.0f%% of the crops now start in the worst %zu; worst: %s\n",
		             epoch, starts.size(), combos.size(), opt.hardCropFraction * 100, keep, where.c_str());
	}

	// ESR per tier on the stress windows (mean over batches), the weights as validate() uses them
	std::vector<double> validateStress() {
		std::vector<double> esr(nt, 0);
		const Weights w = effective();
		for (const auto& crops : stressPlan) {
			Batch vb = makeBatch(crops.data(), static_cast<int>(crops.size()));
			vb.meanEnergy = meanTargetEnergy(vb, loss);
			const EvalResult r = engine->evaluate(w, vb, loss);
			for (int i = 0; i < nt; i++) esr[i] += r.esr[i];
		}
		for (double& e : esr) e /= static_cast<double>(stressPlan.size());
		return esr;
	}

	// tiers whose stress ESR is non-finite or above stressFactor x their best; the bests move only on healthy epochs
	std::vector<int> stressCheck(const std::vector<double>& stress, bool& nonfinite) {
		std::vector<int> bad;
		nonfinite = false;
		for (int i = 0; i < nt; i++) {
			if (!std::isfinite(stress[i])) {
				bad.push_back(i);
				nonfinite = true;
			} else if (std::isfinite(stressBest[i]) && stress[i] > opt.stressFactor * stressBest[i]) {
				bad.push_back(i);
			} else {
				stressBest[i] = std::min(stressBest[i], stress[i]);
			}
		}
		return bad;
	}

	bool fixedWindows() const { return opt.fixedValWindows || ds->holdoutBlocks().size() > 0; }

	// param_train.validate: mean over batches and passes
	std::pair<double, std::vector<double>> validate() {
		// static: every crop of the held-out region, scored as one ratio (a few drawn windows can all be silent)
		const auto plan = opt.staticMode ? planHoldout(*ds, opt.batchSize)
		                                 : planValidation(*ds, valIdx, opt.batchSize, opt.valPasses,
		                                                  fixedWindows() ? windows.get() : nullptr, torch, numpy);
		double energy = 0;
		std::vector<double> num(nt, 0);
		double total = 0;
		std::vector<double> esr(nt, 0);
		const Weights w = effective();
		// the next window batch is cut on another thread while this one is evaluated
		auto cut = [&](size_t k) {
			return std::async(std::launch::async, [&, k] {
				prof::Scope pb(&prof::phaseNs[prof::VBATCH]);
				Batch vb = makeBatch(plan[k].data(), static_cast<int>(plan[k].size()));
				vb.meanEnergy = meanTargetEnergy(vb, loss);
				return vb;
			});
		};
		std::future<Batch> next;
		if (!plan.empty()) next = cut(0);
		for (size_t k = 0; k < plan.size(); k++) {
			const Batch vb = next.get();
			if (k + 1 < plan.size()) next = cut(k + 1);
			const EvalResult r = engine->evaluate(w, vb, loss);
			for (int i = 0; i < nt; i++) {
				total += r.loss[i];
				esr[i] += r.esr[i];
				num[i] += r.num[i];
			}
			energy += r.energy;
		}
		for (int i = 0; i < nt; i++) esr[i] = opt.staticMode ? num[i] / (energy + 1e-12) : esr[i] / plan.size();
		return {total / plan.size(), esr};
	}

	std::vector<float> loudnessRef;   // --loudness-ref clip, read on first export

	void writeNam(const Weights& w, const std::string& path) {
		// param_train's export builds a fresh ParametricA2 to bake each spectral-norm tier into; its (discarded)
		// initial values come from the generator the sampler also uses
		for (int i = 0; i < nt; i++)
			if (spectral[i].on()) initWeights(layouts[i], torch);
		if (!opt.loudnessRef.empty() && loudnessRef.empty()) {
			loudnessRef = readWav(opt.loudnessRef);
			if (loudnessRef.empty()) std::fprintf(stderr, "WARNING: --loudness-ref %s is empty; loudness stays -18.0\n", opt.loudnessRef.c_str());
		}
		writeFileAtomic(path, (opt.staticMode ? exportStaticNam(*engine, w, ds->config, ds->input)
		                                      : exportNam(*engine, w, ds->config, ds->input, loudnessRef)).dump());
	}

	Checkpoint checkpoint(long epoch) const {
		Checkpoint c;
		c.epoch = epoch;
		c.numParams = ds->numParams();
		c.widths = opt.widths;
		c.condHidden = static_cast<int>(opt.condHidden);
		c.model = model;
		if (opt.spectralNorm)
			for (const auto& s : spectral) c.spectral.push_back(s.uv);
		c.opt = adam;
		c.sched = sched;
		c.bestEsr = bestEsr;
		c.bestState = bestState;
		c.torchRng = torch.save();
		c.numpyRng = numpy.save();
		c.captureChain = captureChain;
		c.args = opt.toJson();
		return c;
	}

	std::string inCkptDir(const std::string& name) const { return (fs::path(opt.checkpointDir) / name).string(); }

	// best weights of every tier spliced into one model
	Weights compose() const {
		Weights w = effective();
		for (int i = 0; i < nt; i++)
			if (!bestState[i].empty()) w[i] = bestState[i][i];
		return w;
	}
};

} // namespace

void requestStop() { stopRequested = true; }

int train(Options options) {
	Run run;
	run.opt = std::move(options);
	Options& opt = run.opt;
	if (opt.headScale > 0) {
		Layout::headScaleInit = static_cast<float>(opt.headScale);
		Layout::freezeHeadScale = true;
	}
	const int nt = static_cast<int>(opt.widths.size()), full = nt - 1;
	run.nt = nt;
	run.full = full;
	run.labels = opt.tierLabels();
	for (int w : opt.widths) run.wlabel.push_back("w" + std::to_string(w));
	run.bestEsr.assign(nt, INF);
	run.bestState.resize(nt);
	run.spectral.resize(nt);
	run.frozen.assign(nt, 0);
	for (int i = 0; i < nt; i++)
		run.frozen[i] = std::count(opt.freezeTiers.begin(), opt.freezeTiers.end(), run.labels[i]) > 0;
	run.guard.factor = opt.rollbackFactor;
	run.guard.lrScale = opt.rollbackLrScale;
	run.guard.every = opt.rollbackEvery;
	run.guard.maxRollbacks = opt.maxRollbacks;
	run.guard.resetAfter = opt.rollbackResetEpochs;
	run.guard.patience = std::max(1L, opt.rollbackPatience);
	run.guard.recoverAfter = opt.rollbackLrRecover;

	const CapResult cap =
	    resolveRestartMaxPeriod(opt.restartMaxGiven, opt.restartMaxPeriod, opt.restartPeriod, opt.restartMult);
	if (!cap.error.empty()) throw std::runtime_error(cap.error);
	if (!cap.notice.empty()) std::fprintf(stderr, "  %s\n", cap.notice.c_str());
	opt.restartMaxPeriod = cap.value;
	const StaleResult stale = resolveStaleRules(opt.staleCyclesGiven, opt.staleCycles, opt.staleEpochsGiven,
	                                            opt.staleEpochs, opt.restartMaxPeriod);
	if (!stale.notice.empty()) std::fprintf(stderr, "  %s\n", stale.notice.c_str());
	opt.staleCycles = stale.cycles;
	opt.staleEpochs = stale.epochs;

	run.torch = TorchRng(static_cast<uint64_t>(opt.seed));
	run.numpy = NumpyRng(static_cast<uint32_t>(opt.seed));

	std::fprintf(stderr, "\nLoading dataset from %s ...\n", opt.dataset.c_str());
	if (opt.staticMode)
		run.ds = std::make_unique<Dataset>(opt.dataset, opt.cropLen, opt.holdoutFrac, opt.staticDelay, Dataset::StaticTag{});
	else
		run.ds = std::make_unique<Dataset>(opt.dataset, opt.cropLen, opt.holdoutFrac, opt.mmap);
	Dataset& ds = *run.ds;
	if (opt.condHidden < 0) opt.condHidden = defaultCondHidden(ds.numParams());
	const long nCombos = ds.numCombos();
	const long floor = opt.valSplit > 0 ? static_cast<long>(std::ceil(1 / opt.valSplit)) : 1;
	if (!opt.repeatsGiven) opt.repeats = floor;
	else if (opt.valSplit > 0 && opt.repeats < floor) {
		std::fprintf(stderr, "  NOTE: --repeats %ld raised to %ld (1/val_split)\n", opt.repeats, floor);
		opt.repeats = floor;
	}
	const long nTotal = nCombos * opt.repeats;
	std::fprintf(stderr, "  %ld combos x repeats %ld; %ld steps per epoch\n", nCombos, opt.repeats, opt.stepsPerEpoch);
	if (!opt.modeledBy.empty()) ds.config.set("modeled_by", Json(opt.modeledBy));

	Split split = groupedRandomSplit(nTotal, nCombos, opt.valSplit, static_cast<uint64_t>(opt.seed));
	if (split.val.empty() && !split.train.empty()) {
		split.val.push_back(split.train.back());
		split.train.pop_back();
	}
	if (split.train.empty()) throw std::runtime_error("no training samples");
	run.trainIdx = std::move(split.train);
	run.valIdx = std::move(split.val);
	run.windows = std::make_unique<FixedWindows>(ds, static_cast<uint64_t>(opt.seed));
	std::fprintf(stderr, "  %ld total samples (%zu train, %zu val), %s validation windows\n", nTotal,
	             run.trainIdx.size(), run.valIdx.size(), run.fixedWindows() ? "fixed" : "random");
	if (opt.stressValWindows > 0) {
		// the loudest input windows (chosen from the data), on a seeded sample of combos; a separate RNG, so the
		// training streams are untouched
		const auto starts = ds.stressStarts(opt.stressValWindows);
		std::vector<long> combos(static_cast<size_t>(ds.numCombos()));
		for (size_t i = 0; i < combos.size(); i++) combos[i] = static_cast<long>(i);
		std::mt19937_64 srng(static_cast<uint64_t>(opt.seed) ^ 0x57e55ULL);
		std::shuffle(combos.begin(), combos.end(), srng);
		combos.resize(static_cast<size_t>(std::min<long>(opt.stressValCombos, ds.numCombos())));
		std::sort(combos.begin(), combos.end());
		std::vector<Crop> all;
		for (long c : combos)
			for (long st : starts) all.push_back({c, st});
		for (size_t i = 0; i < all.size(); i += static_cast<size_t>(opt.batchSize))
			run.stressPlan.emplace_back(all.begin() + i, all.begin() + std::min(all.size(), i + static_cast<size_t>(opt.batchSize)));
		run.stressBest.assign(run.nt, INF);
		std::string where;
		for (long st : starts) where += (where.empty() ? "" : ", ") + std::to_string(st);
		std::fprintf(stderr, "  stress validation: %zu loudest windows (start samples %s) x %zu combos, %zu batches/epoch\n",
		             starts.size(), where.c_str(), combos.size(), run.stressPlan.size());
	}

	std::string logCsv = opt.logCsv;
	if (!opt.checkpointDir.empty()) {
		fs::create_directories(opt.checkpointDir);
		if (logCsv.empty()) logCsv = run.inCkptDir("metrics.csv");
		// Export the validation split and its fixed window starts so other trainers can reproduce them.
		Json splitJson = Json::object();
		splitJson.set("seed", Json(static_cast<long>(opt.seed)));
		splitJson.set("crop_len", Json(static_cast<long>(opt.cropLen)));
		splitJson.set("val_passes", Json(static_cast<long>(opt.valPasses)));
		splitJson.set("signal_length", Json(static_cast<long>(ds.signalLength())));
		splitJson.set("train_samples", Json(static_cast<long>(run.trainIdx.size())));
		splitJson.set("val_samples", Json(static_cast<long>(run.valIdx.size())));
		std::set<long> valCombos;
		for (long v : run.valIdx) valCombos.insert(v % nCombos);
		Json combos = Json::array();
		for (long c : valCombos) {
			Json e = Json::object();
			e.set("combo", Json(c));
			Json knobs = Json::array();
			for (int p = 0; p < ds.numParams(); p++) knobs.push(Json(static_cast<double>(ds.knobs(c)[p])));
			e.set("knobs", knobs);
			Json starts = Json::array();
			for (long pass = 0; pass < opt.valPasses; pass++)
				starts.push(Json(static_cast<long>(run.windows->start(c, static_cast<int>(pass)))));
			e.set("starts", starts);
			combos.push(e);
		}
		splitJson.set("val_combos", combos);
		Json holdoutJson = Json::array();
		for (const auto& h : ds.holdoutBlocks()) holdoutJson.push(Json::array().push(Json(h.first)).push(Json(h.second)));
		splitJson.set("holdout_blocks", holdoutJson);
		Json gapJson = Json::array();
		for (const auto& g : ds.trainGaps()) gapJson.push(Json::array().push(Json(g.first)).push(Json(g.second)));
		splitJson.set("train_gaps", gapJson);
		std::ofstream splitOut(run.inCkptDir("val_split.json"));
		splitOut << splitJson.dump() << "\n";
	}
	if (const auto parent = fs::path(opt.output).parent_path(); !parent.empty() && !fs::is_directory(parent))
		throw std::runtime_error("output directory does not exist: " + parent.string());

	for (const auto& [name, mult] : opt.knobBoost)
		if (std::find(ds.paramNames.begin(), ds.paramNames.end(), name) == ds.paramNames.end())
			throw std::runtime_error("--knob-boost: unknown knob '" + name + "'");
	for (int w : opt.widths)
		run.layouts.emplace_back(w, ds.numParams(), static_cast<int>(opt.condHidden));
	// torch draws the narrowest tier, then the widest, then the middle ones
	std::vector<int> order = {0};
	if (nt > 1) order.push_back(full);
	for (int i = 1; i < full; i++) order.push_back(i);
	run.model.resize(nt);
	for (int i : order) run.model[i] = initWeights(run.layouts[i], run.torch);
	if (opt.spectralNorm && opt.initFrom.empty())
		for (int i = 0; i < nt; i++) {
			run.spectral[i].init(run.layouts[i], run.model[i], run.torch);
			// param_train's weight_count() reads every wrapped weight once while still in training mode
			run.spectral[i].iterate(run.layouts[i], run.model[i]);
		}
	std::string desc;
	for (int i = 0; i < nt; i++)
		desc += (i ? ", " : "") + run.wlabel[i] + " (" + std::to_string(run.layouts[i].total) + " weights)";
	std::fprintf(stderr, "\nModel: %s, %d params\n", desc.c_str(), ds.numParams());
	if (!opt.initFrom.empty()) {
		std::fprintf(stderr, "Warm start (weights only) from %s ...\n", opt.initFrom.c_str());
		const Checkpoint c = loadCheckpoint(opt.initFrom);
		bool spectralSource = false;
		for (const auto& s : c.spectral) spectralSource |= !s.empty();
		if (c.numParams != ds.numParams() || c.widths != opt.widths || c.condHidden != opt.condHidden || spectralSource)
			throw std::runtime_error("--init-from checkpoint does not fit this model (widths or knob count differ, "
			                         "or it is a spectral-norm run)");
		run.model = c.model;
		std::string src;
		for (size_t i = 0; i < c.bestEsr.size() && i < run.labels.size(); i++)
			if (std::isfinite(c.bestEsr[i])) src += " " + run.labels[i] + "=" + format("%.6f", c.bestEsr[i]);
		std::fprintf(stderr, "  Loaded weights (source run's best ESR:%s). Optimizer, schedule, and best-ESR tracking "
		                     "start FRESH.\n", src.c_str());
		// clip-then-fine-tune: wrap after loading, leaving frozen tiers as they were
		if (opt.spectralNorm)
			for (int i = 0; i < nt; i++)
				if (!run.frozen[i]) run.spectral[i].init(run.layouts[i], run.model[i], run.torch);
	}
	for (int i = 0; i < nt; i++)
		if (run.frozen[i]) std::fprintf(stderr, "  Frozen tier: %s (not trained)\n", run.labels[i].c_str());
	const long threads = opt.threads ? opt.threads : std::max(1u, std::thread::hardware_concurrency());
	const bool gpu = opt.device == "vulkan";
	const bool half = opt.gpuPrecision == "fp16";
	if (half && !gpu) throw std::runtime_error("--gpu-precision fp16 needs --device vulkan");
	run.engine = std::make_unique<Engine>(run.layouts, static_cast<int>(threads), gpu, half);
	std::fprintf(stderr, "Device: %s, %ld threads\n", gpu ? "vulkan" : "cpu", threads);
	if (half) {
		std::string odd;
		for (const auto& lo : run.layouts)
			if (lo.C % 2) odd += (odd.empty() ? "" : ",") + std::to_string(lo.C);
		std::fprintf(stderr, "GPU precision: fp16 activations in the training steps (validation fp32)%s%s\n",
		             odd.empty() ? "" : "; odd widths run fp32: ", odd.c_str());
	}

	run.adam.init(run.layouts);
	run.adam.initialLr[0] = opt.lr;
	run.adam.initialLr[1] = opt.lr * opt.filmLrMult;

	const Json* cc = ds.config.find("capture_chain");
	run.captureChain = cc ? *cc : Json("unknown");

	const bool openEnded = opt.epochs == 0;
	run.sched.openEnded = openEnded;
	run.sched.t0 = opt.restartPeriod;
	run.sched.tMult = opt.restartMult;
	run.sched.tMax = openEnded ? 1 : opt.epochs;
	run.sched.gamma = openEnded ? 0 : opt.lrGamma;
	run.sched.start(run.adam);

	long startEpoch = 1;
	if (!opt.resume.empty()) {
		std::fprintf(stderr, "Resuming from %s ...\n", opt.resume.c_str());
		Checkpoint c = loadCheckpoint(opt.resume);
		if (c.numParams != ds.numParams() || c.widths != opt.widths || c.condHidden != opt.condHidden)
			throw std::runtime_error("checkpoint does not fit this model (widths or knob count differ)");
		if (const std::string why = chainMismatch(c.captureChain, run.captureChain); !why.empty())
			throw std::runtime_error("capture-chain mismatch between checkpoint and dataset: " + why);
		if (c.sched.openEnded != openEnded)
			throw std::runtime_error("cannot resume across open-ended (--epochs 0) and fixed-epoch runs");
		// The exponential decay (--lr-gamma) does not depend on the epoch count, so an exponential run may
		// be resumed with a new --epochs. A cosine run's curve is fixed by its length, so it may not.
		if (!openEnded && c.sched.gamma != opt.lrGamma)
			throw std::runtime_error("checkpoint was trained with --lr-gamma " + std::to_string(c.sched.gamma) +
			                         "; resume with the same value");
		if (!openEnded && c.sched.gamma == 0 && c.sched.tMax != opt.epochs)
			throw std::runtime_error("a cosine fixed-epoch run can only be resumed with the same --epochs (" +
			                         std::to_string(c.sched.tMax) + ")");
		bool spectralSaved = false;
		for (const auto& s : c.spectral) spectralSaved |= !s.empty();
		if (spectralSaved != opt.spectralNorm)
			throw std::runtime_error(spectralSaved ? "the checkpoint is a --spectral-norm run: pass --spectral-norm"
			                                       : "the checkpoint was trained without --spectral-norm");
		for (int i = 0; i < nt; i++) run.spectral[i].uv = spectralSaved ? c.spectral.at(i) : std::vector<float>();
		run.model = c.model;
		run.adam = c.opt;
		run.sched = c.sched;
		if (!openEnded) run.sched.tMax = opt.epochs; // the exponential path ignores it; keep it honest
		run.sched.tMult = opt.restartMult;
		run.sched.t0 = opt.restartPeriod;
		run.bestEsr = c.bestEsr;
		run.bestState = c.bestState;
		run.bestState.resize(nt);
		run.torch.load(c.torchRng);
		run.numpy.load(c.numpyRng);
		startEpoch = c.epoch + 1;
		if (openEnded) {
			run.sched.capCycle(opt.restartMaxPeriod);
			for (int k = 0; k < 2; k++) run.sched.baseLr[k] = run.adam.initialLr[k];
			run.sched.applyLr(run.adam);
		}
		const Json* was = c.args.find("fixed_val_windows");
		if (was && was->boolean != opt.fixedValWindows)
			std::fprintf(stderr, "  WARNING: --fixed-val-windows changed; stored best ESRs were measured on different "
			                     "windows and are kept.\n");
		std::fprintf(stderr, "  Resumed at epoch %ld, best ESR (full) %.6f\n", c.epoch, run.bestEsr[full]);
	}

	run.loss.mse = opt.loss == "mse";
	run.loss.preEmph = run.loss.mse ? 0.85f : static_cast<float>(opt.preEmph);
	run.loss.floor = static_cast<float>(opt.esrFloor);
	run.loss.mrstftWeight = static_cast<float>(opt.mrstftWeight);

	if (openEnded)
		std::fprintf(stderr, "\nTraining open-ended. Stop with: touch %s (or SIGINT/SIGTERM).\n",
		             opt.checkpointDir.empty() ? "STOP" : run.inCkptDir("STOP").c_str());
	else
		std::fprintf(stderr, "\nTraining %ld epochs ...\n", opt.epochs);

	{
		Json widths = Json::array();
		for (int w : opt.widths) widths.push(Json(w));
		run.emit(event("start").set("static", Json(opt.staticMode)).set("epochs", openEnded ? Json() : Json(opt.epochs))
		             .set("start_epoch", startEpoch).set("steps_per_epoch", opt.stepsPerEpoch).set("widths", widths));
	}

	std::ofstream log;
	if (!logCsv.empty()) {
		std::error_code ec;
		const bool needsHeader = opt.resume.empty() || !(fs::exists(logCsv, ec) && fs::file_size(logCsv, ec) > 0);
		log.open(logCsv, std::ios::binary | (opt.resume.empty() ? std::ios::trunc : std::ios::app));
		if (!log) throw std::runtime_error("cannot write " + logCsv);
		if (needsHeader) {
			log << "epoch,train_loss,val_loss,";
			for (const auto& w : run.wlabel) log << "val_esr_" << w << ',';
			log << "lr,elapsed_s,cycle_t_cur,cycle_t_i,eta_max\r\n";
		}
	}

	if ((run.guard.enabled() || run.stressOn()) && !logCsv.empty()) {
		const fs::path lp(logCsv);
		const std::string ep = (lp.parent_path() / (lp.stem().string() + "_events.csv")).string();
		run.learnedPath = (lp.parent_path() / (lp.stem().string() + "_learned.csv")).string();
		std::error_code ec;
		const bool header = opt.resume.empty() || !(fs::exists(ep, ec) && fs::file_size(ep, ec) > 0);
		run.eventLog.open(ep, std::ios::binary | (opt.resume.empty() ? std::ios::trunc : std::ios::app));
		if (!run.eventLog) throw std::runtime_error("cannot write " + ep);
		if (header)
			run.eventLog << "epoch,event,val_esr,best_val_esr,stress_esr,best_stress_esr,learned_esr,best_learned_esr,spiked_steps,restored_epoch,"
			                "rollbacks_used,rollbacks_max,guard_can_rollback,pinned_crops,detail\r\n";
	}

	std::ofstream stressLog;
	if (run.stressOn() && !logCsv.empty()) {
		const fs::path lp(logCsv);
		const std::string sp = (lp.parent_path() / (lp.stem().string() + "_stress.csv")).string();
		std::error_code ec;
		const bool header = opt.resume.empty() || !(fs::exists(sp, ec) && fs::file_size(sp, ec) > 0);
		stressLog.open(sp, std::ios::binary | (opt.resume.empty() ? std::ios::trunc : std::ios::app));
		if (!stressLog) throw std::runtime_error("cannot write " + sp);
		if (header) {
			stressLog << "epoch,";
			for (const auto& w : run.wlabel) stressLog << "stress_esr_" << w << ',';
			for (const auto& w : run.wlabel) stressLog << "learned_esr_" << w << ',';
			stressLog << "pinned_crops,pinned_draws,spiked_steps,max_step_loss\r\n";
		}
	}

	std::ofstream traceLog;
	if (opt.traceWeights && !logCsv.empty()) {
		const fs::path lp(logCsv);
		const std::string tp = (lp.parent_path() / (lp.stem().string() + "_weights.csv")).string();
		std::error_code ec;
		const bool header = opt.resume.empty() || !(fs::exists(tp, ec) && fs::file_size(tp, ec) > 0);
		traceLog.open(tp, std::ios::binary | (opt.resume.empty() ? std::ios::trunc : std::ios::app));
		if (!traceLog) throw std::runtime_error("cannot write " + tp);
		if (header) run.traceHeader(traceLog);
	}

	if (opt.bestGateFactor > 0) run.watchInit();
	if (opt.focusFraction > 0 && !opt.focusCombos.empty()) {
		std::vector<long> focus;
		for (size_t p = 0; p < opt.focusCombos.size();) {
			const size_t q = opt.focusCombos.find(',', p);
			const long c = std::stol(opt.focusCombos.substr(p, q == std::string::npos ? q : q - p));
			p = q == std::string::npos ? opt.focusCombos.size() : q + 1;
			if (c < 0 || c >= ds.numCombos()) throw std::runtime_error("--focus-combos: no combination " + std::to_string(c));
			focus.push_back(c);
		}
		run.ds->setFocus(focus, opt.focusFraction);
		std::fprintf(stderr, "Focus: %.0f%% of the training crops come from %zu combination(s)\n", opt.focusFraction * 100, focus.size());
	}
	if (!opt.scoreWeights.empty()) {
		run.scoreWeights(opt.scoreWeights);
		return 0;
	}
	if (!opt.probeWeights.empty()) {
		run.probe(opt.probeWeights);
		return 0;
	}
	if (!opt.dumpWeightsDir.empty()) fs::create_directories(opt.dumpWeightsDir);

	const auto t0 = std::chrono::steady_clock::now();
	long epoch = startEpoch - 1, completed = 0, staleCycles = 0, staleEpochs = 0;
	bool cycleImproved = false, autoStop = false, stopped = false;
	std::vector<double> bestHist; // best validation ESR of the widest tier after each epoch, for the plateau rule
	const long planned = openEnded ? 0 : opt.epochs;
	const PlateauRule plateauRule = resolvePlateauRule(opt.plateauGain, opt.plateauWindow, opt.plateauArmEpoch, opt.plateauArmLr, planned);
	if (opt.plateauGain > 0 && plateauRule.window <= 0)
		std::fprintf(stderr, "  --plateau-gain needs --plateau-window on an open-ended run; the plateau rule is off.\n");
	else if (opt.plateauGain > 0)
		std::fprintf(stderr, "  plateau rule: stop when the best ESR gains < %.2f%% over %ld epochs, armed from epoch %ld once lr <= %.0f%% of its start\n",
		             100 * opt.plateauGain, plateauRule.window, plateauRule.armEpoch, 100 * plateauRule.armLrFrac);
	while (true) {
		epoch++;
		if (!openEnded && epoch > opt.epochs) break;
		const auto epochStart = std::chrono::steady_clock::now();
		const double trainLoss = run.trainEpoch(epoch);
		if (run.skippedSteps)
			std::fprintf(stderr, "  [guard] epoch %ld: %ld non-finite-gradient step(s) dropped so far\n", epoch,
			             run.skippedSteps);
		const double secPerStep =
		    std::chrono::duration<double>(std::chrono::steady_clock::now() - epochStart).count() / opt.stepsPerEpoch;
		const auto [valLoss, esr] = run.validate();
		if (!opt.dumpWeightsDir.empty()) {
			std::ofstream wf((fs::path(opt.dumpWeightsDir) / ("epoch_" + std::to_string(epoch) + ".bin")).string(), std::ios::binary);
			wf.write(reinterpret_cast<const char*>(run.model[0].data()), static_cast<std::streamsize>(run.model[0].size() * sizeof(float)));
		}
		run.sched.step(run.adam);
		const long nominal = run.sched.tI;
		const long early = openEnded ? run.sched.earlyRestartAtFloor(run.adam, opt.restartLrFloor) : 0;
		if (early)
			std::fprintf(stderr, "  [restart] early: lr below %g after %ld of %ld cycle epochs\n", opt.restartLrFloor,
			             early, nominal);

		std::vector<double> stress;
		std::vector<int> stressBad;
		bool stressNonfinite = false;
		if (run.stressOn()) {
			stress = run.validateStress();
			stressBad = run.stressCheck(stress, stressNonfinite);
		}
		if (!run.learned.empty()) {
			for (int i : run.learnedCheck(stressNonfinite))
				if (std::find(stressBad.begin(), stressBad.end(), i) == stressBad.end()) stressBad.push_back(i);
		}
		if (opt.hardCropFraction > 0 && opt.hardCropEvery > 0 && epoch % opt.hardCropEvery == 0 && !opt.staticMode) run.rescoreHardWindows(epoch);
		const bool spikeBad = opt.rollbackSpikeSteps > 0 && run.epochSpikes >= opt.rollbackSpikeSteps;
		run.calmStreak = run.epochSpikes == 0 ? run.calmStreak + 1 : 0;
		if (run.guard.enabled()) run.guardEpoch(epoch, esr, stress, stressBad, stressNonfinite, spikeBad);

		if (traceLog.is_open()) run.traceRow(traceLog, epoch, esr, run.sched.lastLr[0]);
		std::vector<char> isNew(nt, 0);
		if (opt.bestGateFactor > 0 && opt.bestGateScanEvery > 0 && epoch % opt.bestGateScanEvery == 0 && !opt.staticMode)
			run.scanWatch(epoch, run.effective()[full], esr, stress);
		bool anyNew = false;
		for (int i = 0; i < nt; i++) {
			if (!(esr[i] < run.bestEsr[i])) continue;
			if (std::find(stressBad.begin(), stressBad.end(), i) != stressBad.end()) {
				std::fprintf(stderr, "  [stress] epoch %ld: %s val ESR %.6f would be a new best but its stress ESR %.4g is "
				                     "unhealthy; not kept\n", epoch, run.wlabel[i].c_str(), esr[i], stress[i]);
				continue;
			}
			if (i == full && opt.bestGateFactor > 0 && !run.watch.empty() && epoch > opt.bestGateWarmup) {
				std::string why;
				run.gateLrRatio = std::clamp(run.sched.lastLr[0] / std::max(opt.lr, 1e-30), 0.0, 1.0);
				if (run.watchOk(run.effective()[i], esr[i], why)) {
					run.gateRefusals = 0;
					run.gateLifted = false;
				} else if (!run.gateLifted) {
					run.gateRefusals++;
					if (opt.bestGateGiveUp > 0 && run.gateRefusals >= opt.bestGateGiveUp) {
						run.gateLifted = true;
						std::fprintf(stderr, "WARNING: epoch %ld: the best gate refused %ld epochs in a row (%s); accepting new bests "
						                     "again until the watched combinations pass. The export gate will say whether any best is clean.\n",
						             epoch, run.gateRefusals, why.c_str());
						run.logEvent(epoch, "best_gate_lifted", esr, stress, -1, why);
					} else {
						std::fprintf(stderr, "  [watch] epoch %ld: %s val ESR %.6f would be a new best but %s; not kept\n", epoch,
						             run.wlabel[i].c_str(), esr[i], why.c_str());
						run.logEvent(epoch, "best_rejected", esr, stress, -1, why);
						continue;
					}
				}
			}
			run.bestEsr[i] = esr[i];
			run.bestState[i] = run.effective();
			if (i == full && opt.exportGateFactor > 0) {
				run.fullBests.emplace_back(epoch, run.bestState[i]);
				while (static_cast<long>(run.fullBests.size()) > std::max(1L, opt.exportGateKeep)) run.fullBests.pop_front();
			}
			isNew[i] = 1;
			anyNew = true;
			if (!opt.checkpointDir.empty()) {
				Checkpoint c = run.checkpoint(epoch);
				c.bestState.clear(); // as param_train's best files: model, optimiser, schedule, best values
				c.bestState.resize(nt);
				const std::string file = i == full ? "best.ckpt" : "best_" + run.labels[i] + ".ckpt";
				saveCheckpoint(run.inCkptDir(file), c);
			}
			run.writeNam(run.bestState[i], namVariant(opt.output, "best_" + run.labels[i]));
		}
		if (anyNew) {
			cycleImproved = true;
			staleEpochs = 0;
			const bool every = std::none_of(run.bestState.begin(), run.bestState.end(),
			                                [](const Weights& w) { return w.empty(); });
			if (!opt.checkpointDir.empty() && nt > 1 && every)
				run.writeNam(run.compose(), namVariant(opt.output, "optimal"));
		} else {
			staleEpochs++;
		}

		const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		const double lrNow = run.sched.lastLr[0];
		std::string esrText;
		for (int i = 0; i < nt; i++)
			esrText += (i ? "  " : "") + run.wlabel[i] + "=" + format("%.6f", esr[i]) + (isNew[i] ? "*" : "");
		std::fprintf(stderr, "  [%4ld/%s]  train=%.6f  val_loss=%.6f  ESR[%s]  lr=%.2e  (%.2fh, %.3f s/step)\n", epoch,
		             openEnded ? "inf" : std::to_string(opt.epochs).c_str(), trainLoss, valLoss, esrText.c_str(), lrNow,
		             elapsed / 3600, secPerStep);
		if (run.stressOn()) {
			std::string st;
			for (int i = 0; i < nt; i++) st += (i ? "  " : "") + run.wlabel[i] + "=" + format("%.6f", stress[i]);
			std::fprintf(stderr, "                stress ESR[%s]  spiked steps %ld  max step loss %.4g\n", st.c_str(),
			             run.epochSpikes, run.epochMaxLoss);
			if (stressLog.is_open()) {
				stressLog << epoch << ',';
				for (double e : stress) stressLog << format("%.8f", e) << ',';
				for (int i = 0; i < nt; i++) stressLog << (static_cast<size_t>(i) < run.learnedLast.size() ? format("%.8f", run.learnedLast[i]) : std::string()) << ',';
				stressLog << run.learned.size() << ',' << ds.takePinnedDrawn() << ',' << run.epochSpikes << ',' << format("%.6g", run.epochMaxLoss) << "\r\n";
				stressLog.flush();
			}
		}
		if (log.is_open()) {
			log << epoch << ',' << format("%.8f", trainLoss) << ',' << format("%.8f", valLoss) << ',';
			for (double e : esr) log << format("%.8f", e) << ',';
			log << format("%.2e", lrNow) << ',' << format("%.1f", elapsed) << ',';
			if (openEnded) log << run.sched.tCur << ',' << run.sched.tI << ',';
			else log << ",,";
			log << format("%.3e", run.adam.initialLr[0]) << "\r\n";
			log.flush();
		}
		if (!opt.checkpointDir.empty()) saveCheckpoint(run.inCkptDir("latest.ckpt"), run.checkpoint(epoch));
		completed++;
		if (opt.progressJson) {
			Json fresh = Json::array();
			for (int i = 0; i < nt; i++) fresh.push(Json(static_cast<bool>(isNew[i])));
			run.emit(event("epoch").set("epoch", epoch).set("epochs", openEnded ? Json() : Json(opt.epochs))
			             .set("train_loss", num(trainLoss)).set("val_loss", num(valLoss)).set("esr", nums(esr))
			             .set("best_esr", nums(run.bestEsr)).set("new_best", fresh).set("lr", num(lrNow))
			             .set("elapsed_s", num(elapsed))
			             .set("eta_s", openEnded ? Json() : num(elapsed / completed * (opt.epochs - epoch))));
		}

		const bool cycleEnded = openEnded && run.sched.tCur == 0;
		if (cycleEnded && opt.restartDecay != 1.0) {
			const double len = early ? static_cast<double>(early)
			                         : static_cast<double>(run.sched.tI) / std::max(1L, opt.restartMult);
			const double f = std::pow(opt.restartDecay, len / opt.restartPeriod);
			for (int k = 0; k < 2; k++) {
				run.adam.initialLr[k] *= f;
				run.sched.baseLr[k] = run.adam.initialLr[k];
			}
			std::fprintf(stderr, "  [restart] cycle_len=%.0f  decay_factor=%.4f  eta_max[0] -> %.3e\n", len, f,
			             run.adam.initialLr[0]);
		}
		if (cycleEnded) run.sched.capCycle(opt.restartMaxPeriod);
		if (cycleEnded && !opt.checkpointDir.empty() && opt.cycleCheckpoints)
			saveCheckpoint(run.inCkptDir("cycle_" + std::to_string(epoch) + ".ckpt"), run.checkpoint(epoch));

		if (cycleEnded) {
			staleCycles = cycleImproved ? 0 : staleCycles + 1;
			std::fprintf(stderr, "  [cycle end @ epoch %ld] %s -- next cycle %ld ep\n", epoch,
			             cycleImproved ? "new best(s) this cycle" : "no improvement", run.sched.tI);
			cycleImproved = false;
			if (opt.staleCycles > 0 && staleCycles >= opt.staleCycles) {
				std::fprintf(stderr, "[stop] %ld consecutive cycles without a new best.\n", opt.staleCycles);
				autoStop = true;
			}
		}
		if (openEnded && opt.staleEpochs > 0 && !autoStop && staleEpochs >= opt.staleEpochs) {
			std::fprintf(stderr, "[stop] %ld consecutive epochs without a new best.\n", opt.staleEpochs);
			autoStop = true;
		}
		bestHist.push_back(run.bestState[full].empty() ? 1e30 : run.bestEsr[full]);
		if (opt.plateauGain > 0 && plateauRule.window > 0 && !autoStop && !run.bestState[full].empty()) {
			const double lr0 = run.adam.initialLr[0];
			const PlateauVerdict pv = checkPlateau(plateauRule, bestHist, lr0 > 0 ? lrNow / lr0 : 1.0);
			if (pv.fire) {
				char buf[256];
				std::snprintf(buf, sizeof buf, "best ESR %.6f gained %.2f%% over the last %ld epochs (< %.2f%%) at lr %.2e",
				              run.bestEsr[full], 100 * pv.gain, plateauRule.window, 100 * opt.plateauGain, lrNow);
				const std::string why = buf;
				std::fprintf(stderr, "[stop] plateau: %s.\n", why.c_str());
				run.logEvent(epoch, "plateau_stop", {}, {}, -1, why);
				autoStop = true;
				stopped = true;
			}
		}
		if (autoStop && (openEnded || stopped)) break;
		if ((openEnded || epoch < opt.epochs) && shouldStop(opt.checkpointDir)) {
			stopped = true;
			if (!openEnded)
				std::fprintf(stderr, "[stop] stopped after epoch %ld of %ld.\n", epoch, opt.epochs);
			break;
		}
	}

	const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::fprintf(stderr, "\nTraining finished (%.0fs, %.1fs/epoch, %ld epochs)\n", elapsed,
	             elapsed / std::max(1L, completed), completed);
	if (run.guard.enabled() || run.stressOn()) {
		const std::string sum = "rollbacks " + std::to_string(run.guard.rollbacks) + "/" + std::to_string(run.guard.maxRollbacks) +
		                        (run.guard.canRollback() ? "" : " (none left)") + "; steps skipped " + std::to_string(run.spikedTotal) +
		                        "; pinned failing crops " + std::to_string(run.learned.size());
		std::fprintf(stderr, "Guard summary: %s\n", sum.c_str());
		run.logEvent(completed, "summary", {}, {}, -1, sum);
	}
	std::string bests;
	for (int i = 0; i < nt; i++)
		if (!run.bestState[i].empty())
			bests += (bests.empty() ? "" : ", ") + run.wlabel[i] + " " + format("%.6f", run.bestEsr[i]);
	std::fprintf(stderr, "Best validation ESR by tier: %s\n", bests.c_str());

	for (int i = 0; i < full; i++)
		if (!run.bestState[i].empty()) run.writeNam(run.bestState[i], namVariant(opt.output, "best_" + run.labels[i]));
	// the final model: each tier's own best-epoch weights
	Weights final = run.effective();
	if (!run.bestState[full].empty()) {
		final = run.bestState[full];
		for (int i = 0; i < full; i++)
			if (!run.bestState[i].empty()) final[i] = run.bestState[i][i];
		std::fprintf(stderr, "  Composed best-of-every-tier container\n");
	}

	// Export gate: validation cannot see a few combinations that run away (Dumble probes 3, 4 and 6 each exported a best with
	// 9 combinations above ESR 10 and a validation ESR of 0.03), so score the newest bests per combination and export the
	// newest with none above factor x the median ESR (or non-finite); with none passing, the one with the fewest.
	if (opt.exportGateFactor > 0 && !opt.staticMode && !run.fullBests.empty()) {
		std::fprintf(stderr, "\nExport gate: per-combination ESR of the last %zu best(s), pass = none above %gx the median ...\n",
		             run.fullBests.size(), opt.exportGateFactor);
		long pick = -1, pickBad = std::numeric_limits<long>::max();
		for (long k = static_cast<long>(run.fullBests.size()) - 1; k >= 0; k--) {
			const auto& [ep, w] = run.fullBests[k];
			std::vector<long> allC(static_cast<size_t>(ds.numCombos()));
			std::iota(allC.begin(), allC.end(), 0L);
			std::vector<double> esr = perComboEsr(*run.engine, full, w[full], ds, allC, run.gateMinDen());
			std::vector<double> fin;
			for (double e : esr) if (std::isfinite(e)) fin.push_back(e);
			std::sort(fin.begin(), fin.end());
			const double med = fin.empty() ? 0.0 : fin[fin.size() / 2];
			long bad = static_cast<long>(esr.size() - fin.size());
			for (double e : fin) if (e > opt.exportGateFactor * med) bad++;
			std::fprintf(stderr, "  best of epoch %ld: median ESR %.4g, max %.4g, %ld combination(s) beyond the gate -> %s\n",
			             ep, med, fin.empty() ? 0.0 : fin.back(), bad, bad == 0 ? "PASS" : "fail");
			run.logEvent(ep, bad == 0 ? "export_gate_pass" : "export_gate_fail", {}, {}, -1,
			             "median " + format("%.4g", med) + "; " + std::to_string(bad) + " beyond " + format("%g", opt.exportGateFactor) + "x");
			if (bad < pickBad) { pickBad = bad; pick = k; }
			if (bad == 0) break;
		}
		if (pick >= 0) {
			final[full] = run.fullBests[pick].second[full];
			if (pickBad == 0)
				std::fprintf(stderr, "  Exporting the epoch-%ld best (passes the gate)\n", run.fullBests[pick].first);
			else
				std::fprintf(stderr, "WARNING: no recent best passes the export gate; exporting the epoch-%ld best, which has the "
				                     "fewest (%ld) combinations beyond it\n", run.fullBests[pick].first, pickBad);
		}
	}
	if (!opt.skipParamSensitivity && !opt.staticMode) {
		std::fprintf(stderr, "\nParameter sensitivity check ...\n");
		const std::vector<float> clip(ds.input.begin(), ds.input.begin() + std::min<size_t>(ds.input.size(), 48000));
		for (int i = 0; i < nt; i++) {
			const auto s = paramSensitivity(*run.engine, i, final[i], clip);
			for (size_t p = 0; p < s.size(); p++) {
				std::fprintf(stderr, "  [%s] %s: max_diff = %.6f\n", run.wlabel[i].c_str(), ds.paramNames[p].c_str(), s[p]);
				if (s[p] < 1e-6)
					std::fprintf(stderr, "WARNING:   [%s] %s: output doesn't change with this param (max_diff=%.2e) -- model "
					                     "may be ignoring knobs\n", run.wlabel[i].c_str(), ds.paramNames[p].c_str(), s[p]);
			}
		}
	}
	if (!opt.skipPerComboEsr && !opt.staticMode) {
		std::fprintf(stderr, "\nPer-combination ESR check ...\n");
		std::vector<std::vector<double>> knobs;
		for (long c = 0; c < ds.numCombos(); c++) knobs.push_back(ds.knobValues(c));
		for (int i = 0; i < nt; i++) {
			const auto esr = perComboEsr(*run.engine, i, final[i], ds);
			std::fprintf(stderr, "\n%s\n", perComboSummary(ds.paramNames, knobs, esr, run.wlabel[i]).c_str());
			if (!opt.checkpointDir.empty()) {
				const std::string path = run.inCkptDir("per_combo_esr_" + run.wlabel[i] + ".csv");
				writeFileAtomic(path, perComboCsv(ds.paramNames, knobs, esr));
				std::fprintf(stderr, "  Wrote %s\n", path.c_str());
			}
		}
	}

	std::fprintf(stderr, "\nExporting to %s ...\n", opt.output.c_str());
	run.writeNam(final, opt.output);
	std::fprintf(stderr, "  Architecture: %s\n", opt.staticMode ? "WaveNet (static, FiLM folded)" : "SlimmableContainer");
	for (int i = 0; i < nt; i++) {
		const double v = std::nearbyint(static_cast<double>(i + 1) / nt * 1e6) / 1e6;
		std::fprintf(stderr, "    max_value=%s  %dch  %zu weights\n", pythonFloat(v).c_str(), run.layouts[i].C,
		             run.layouts[i].total);
	}
	std::fprintf(stderr, "  Verifying round-trip ...\n");
	const NamModel back = readNam(opt.output);
	for (int i = 0; i < nt; i++) {
		const double d = outputDifference(*run.engine, i, final[i], back.weights.at(i));
		std::fprintf(stderr, "    [%s] round-trip %s max_diff=%.2e\n", run.wlabel[i].c_str(), d <= (opt.staticMode ? 1e-4 : 1e-6) ? "OK" : "WARN", d);
	}
	std::fprintf(stderr, "\nDone. Model saved to %s\n", opt.output.c_str());
	run.emit(event("done").set("output", opt.output).set("stopped", Json(stopped)).set("epoch", startEpoch - 1 + completed)
	             .set("best_esr", nums(run.bestEsr)));
	return 0;
}

} // namespace pnam
