// SPDX-License-Identifier: MIT
// pnam-tests GROUP FIXTURE_DIR TOY_DATASET_TOOL WORK_DIR
// Compares against values computed by PyTorch from param_train.py (tools/make_reference.py).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <thread>

#ifdef _WIN32
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define close _close
#define fileno _fileno
#else
#include <unistd.h>
#endif

#include "align.h"
#include "audio_io.h"
#include "checkpoint.h"
#include "dataset.h"
#include "engine.h"
#include "export.h"
#include "guard.h"
#include "init.h"
#include "options.h"
#include "optim.h"
#include "report.h"
#include "scan.h"
#include "schedule.h"
#include "spectral.h"
#include "trainer.h"

using namespace pnam;
namespace fs = std::filesystem;

static int failures = 0, checks = 0;
static std::string fixtures, toyTool, work;

static void check(bool ok, const std::string& what, double value, double limit) {
	std::printf("%s %-52s %.3g (limit %.3g)\n", ok ? "ok  " : "FAIL", what.c_str(), value, limit);
	checks++;
	if (!ok) failures++;
}
static void below(const std::string& what, double value, double limit) { check(value <= limit, what, value, limit); }

static std::vector<float> f32(const std::string& name) {
	const std::string s = readFile(fixtures + "/" + name + ".f32");
	std::vector<float> v(s.size() / 4);
	std::memcpy(v.data(), s.data(), s.size());
	return v;
}
static const Json& reference() {
	static const Json j = Json::parse(readFile(fixtures + "/reference.json"));
	return j;
}

static double relL2(const std::vector<float>& a, const std::vector<float>& b) {
	if (a.size() != b.size()) return 1e9;
	double d = 0, n = 0;
	for (size_t i = 0; i < a.size(); i++) {
		d += (double)(a[i] - b[i]) * (a[i] - b[i]);
		n += (double)b[i] * b[i];
	}
	return std::sqrt(d / std::max(n, 1e-300));
}
static double maxRel(double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-300); }

static Batch fixtureBatch(const Json& meta, bool quiet) {
	Batch b;
	b.B = (int)meta.at("B").asNumber();
	b.T = (long)meta.at("T").asNumber();
	b.audio = f32("batch_audio");
	b.target = f32(quiet ? "batch_target_quiet" : "batch_target");
	b.knobs = f32("batch_knobs");
	return b;
}
static std::vector<Layout> twoTiers(int P) { return {Layout(4, P), Layout(8, P)}; }
static std::vector<std::vector<float>> initModel(int P, uint64_t seed) {
	TorchRng rng(seed);
	std::vector<std::vector<float>> w;
	for (const auto& lo : twoTiers(P)) w.push_back(initWeights(lo, rng));
	return w;
}
static std::vector<std::vector<float>> fixtureModel() {
	return {f32("init_p2_w4"), f32("init_p2_w8")};
}

static void testModel() {
	const Json& meta = reference().at("batch");
	const Batch b = fixtureBatch(meta, false);
	Engine e(twoTiers(2), 2);
	const auto w = fixtureModel();
	for (int i = 0; i < 2; i++) {
		const std::string tier = i ? "w8" : "w4";
		std::vector<float> y;
		e.forward(i, w[i], b, y);
		below("output rel L2 vs float64 PyTorch " + tier, relL2(y, f32("output_" + tier)), 1e-6);
		// chunked rendering of a long signal equals one causal pass
		std::vector<float> longAudio;
		for (int r = 0; r < 40; r++) longAudio.insert(longAudio.end(), b.audio.begin(), b.audio.begin() + b.T);
		Batch one;
		one.B = 1;
		one.T = (long)longAudio.size();
		one.audio = longAudio;
		one.knobs = {b.knobs[0], b.knobs[1]};
		std::vector<float> whole;
		e.forward(i, w[i], one, whole);
		below("render() vs single pass rel L2 " + tier, relL2(e.render(i, w[i], longAudio, one.knobs), whole), 1e-6);
	}
}

static void testLoss() {
	const Json& meta = reference().at("batch");
	const auto w = fixtureModel();
	Engine e(twoTiers(2), 3), single(twoTiers(2), 1);
	for (const auto& [name, v] : meta.at("variants").members) {
		const Batch b = fixtureBatch(meta, v.at("quiet").boolean);
		LossConfig cfg;
		if (name == "mse") cfg.mse = true;
		if (name == "noemph") cfg.preEmph = 0;
		if (name == "nomrstft") cfg.mrstftWeight = 0;
		const EvalResult r = e.evaluate(w, b, cfg);
		std::vector<std::vector<float>> g, g1;
		const double total = e.step(w, b, cfg, g);
		double ref = 0;
		for (int i = 0; i < 2; i++) {
			const std::string tier = i ? "w8" : "w4";
			const double want = v.at("loss").items[i].asNumber();
			ref += want;
			below(name + " loss rel error " + tier, maxRel(r.loss[i], want), 2e-6);
			below(name + " ESR rel error " + tier, maxRel(r.esr[i], v.at("esr").items[i].asNumber()), 5e-6);
			below(name + " gradient rel L2 " + tier, relL2(g[i], f32("grad_" + name + "_" + tier)), 1e-5);
		}
		below(name + " summed step loss rel error", maxRel(total, ref), 2e-6);
		single.step(w, b, cfg, g1);
		check(g == g1, name + " gradients identical with 1 and 3 threads", g == g1 ? 0 : 1, 0);
	}
}

static void testInit() {
	for (const auto& c : reference().at("init").items) {
		const int P = (int)c.at("P").asNumber();
		const auto w = initModel(P, (uint64_t)c.at("seed").asNumber());
		for (int i = 0; i < 2; i++) {
			const std::string n = "init_p" + std::to_string(P) + (i ? "_w8" : "_w4");
			const auto ref = f32(n);
			double m = ref.size() == w[i].size() ? 0 : 1e9;
			for (size_t k = 0; m < 1e8 && k < ref.size(); k++) m = std::max(m, (double)std::fabs(ref[k] - w[i][k]));
			below(n + " max abs difference from torch init", m, 1e-6);
		}
	}
}

static void testRng() {
	const Json& r = reference();
	NumpyRng np(123);
	// reference draws are consecutive over the three ranges, in file order
	for (const auto& [n, values] : r.at("np_randint").members) {
		int bad = 0;
		for (const auto& v : values.items) bad += np.randint((uint32_t)std::stoul(n)) != (uint32_t)v.asNumber();
		below("np.random.randint(0," + n + ") mismatches", bad, 0);
	}
	for (const auto& c : r.at("default_rng").items) {
		std::vector<uint64_t> ent;
		for (const auto& v : c.at("entropy").items) ent.push_back((uint64_t)v.asNumber());
		NumpyPcg64 g(ent);
		const uint32_t n = (uint32_t)c.at("n").asNumber();
		int bad = 0;
		for (const auto& v : c.at("values").items) bad += g.integers(n) != (uint32_t)v.asNumber();
		below("default_rng.integers(0," + std::to_string(n) + ") mismatches", bad, 0);
	}
	for (const auto& c : r.at("split").items) {
		const long nc = (long)c.at("combos").asNumber(), rep = (long)c.at("repeats").asNumber();
		const Split s = groupedRandomSplit(nc * rep, nc, c.at("val_split").asNumber(), (uint64_t)c.at("seed").asNumber());
		auto same = [](const std::vector<long>& a, const Json& j) {
			if (a.size() != j.items.size()) return false;
			for (size_t i = 0; i < a.size(); i++)
				if (a[i] != (long)j.items[i].asNumber()) return false;
			return true;
		};
		const bool ok = same(s.train, c.at("train")) && same(s.val, c.at("val"));
		check(ok, "grouped_random_split " + std::to_string(nc) + "x" + std::to_string(rep), ok ? 0 : 1, 0);
	}
}

static void testOptim() {
	const Json& r = reference().at("adamw");
	const auto lo = twoTiers(2);
	auto w = fixtureModel();
	AdamW opt;
	opt.init(lo);
	opt.lr[0] = opt.initialLr[0] = 3e-4;
	opt.lr[1] = opt.initialLr[1] = 1.5e-3;
	double normErr = 0;
	for (int step = 0; step < (int)r.at("steps").asNumber(); step++) {
		std::vector<std::vector<float>> g;
		for (int t = 0; t < 2; t++) {
			g.emplace_back(lo[t].total);
			for (size_t i = 0; i < lo[t].total; i++)
				g[t][i] = (float)(std::sin((double)i * 0.37 + step + t) * (step % 3 ? 0.5 : 1e-4));
		}
		const double n = clipGradNorm(g, lo, 1.0)[0];
		normErr = std::max(normErr, maxRel(n, r.at("norms").items[step].asNumber()));
		opt.step(w, g, lo);
	}
	below("gradient norm rel error (max over steps)", normErr, 1e-5);
	for (int i = 0; i < 2; i++) {
		const std::string tier = i ? "w8" : "w4";
		const auto ref = f32("adamw_" + tier);
		double m = 0;
		for (size_t k = 0; k < ref.size(); k++) m = std::max(m, (double)std::fabs(ref[k] - w[i][k]));
		below("weights after 20 AdamW steps, max abs diff " + tier, m, 2e-6);
	}
}

static void testPlateau() {
	// a curve that decays then flattens: best[i] = 0.01 + 0.09 * exp(-i/60), a run of 800 planned epochs
	auto curve = [](long n) {
		std::vector<double> b;
		for (long i = 0; i < n; i++) b.push_back(0.01 + 0.09 * std::exp(-i / 60.0));
		return b;
	};
	const PlateauRule r = resolvePlateauRule(0.025, 0, -1, 0.2, 800);
	check(r.window == 96 && r.armEpoch == 400, "plateau defaults: 12% window, half-run arm", static_cast<double>(r.window), 96);
	check(resolvePlateauRule(0.025, 0, -1, 0.2, 100).window == 20, "plateau window floor is 20 epochs", 20, 20);
	check(resolvePlateauRule(0.025, 0, -1, 0.2, 0).window == 0, "open-ended run has no default window", 0, 0);
	check(!checkPlateau(r, curve(300), 0.1).fire, "not armed before the arm epoch", 0, 0);
	check(!checkPlateau(r, curve(500), 0.5).fire, "not armed while the learning rate is high", 0, 0);
	const PlateauVerdict flat = checkPlateau(r, curve(600), 0.1);
	check(flat.armed && flat.fire && flat.gain < 0.025, "fires on a flat tail", flat.gain, 0.025);
	std::vector<double> steady;
	for (long i = 0; i < 600; i++) steady.push_back(0.05 * std::pow(0.999, i)); // 0.1% per epoch: ~9% per 96 epochs
	check(!checkPlateau(r, steady, 0.1).fire, "does not fire while still improving", 0, 0);
	check(!checkPlateau(resolvePlateauRule(0, 0, -1, 0.2, 800), curve(600), 0.1).fire, "gain 0 = off", 0, 0);
	check(!checkPlateau(r, curve(50), 0.1).fire, "needs more history than the window", 0, 0);
}

static void testSchedule() {
	const Json& r = reference();
	int n = 0;
	for (const auto& c : r.at("schedule_open").items) {
		auto num = [&](const char* k) { return c.at(k).asNumber(); };
		AdamW opt;
		opt.initialLr[0] = num("lr");
		opt.initialLr[1] = 5 * num("lr");
		Schedule s;
		s.openEnded = true;
		s.t0 = (long)num("period");
		s.tMult = (long)num("mult");
		s.start(opt);
		double err = 0;
		int bad = 0;
		for (const auto& row : c.at("rows").items) {
			s.step(opt);
			const long early = s.earlyRestartAtFloor(opt, num("floor"));
			err = std::max(err, maxRel(s.lastLr[0], row.items[0].asNumber()));
			err = std::max(err, maxRel(opt.lr[1], row.items[1].asNumber()));
			bad += s.tCur != (long)row.items[2].asNumber() || s.tI != (long)row.items[3].asNumber();
			err = std::max(err, maxRel(opt.initialLr[0], row.items[4].asNumber()));
			const bool ended = s.tCur == 0;
			if (ended && num("decay") != 1.0) {
				const double len = early ? (double)early : (double)s.tI / std::max(1L, s.tMult);
				const double f = std::pow(num("decay"), len / num("period"));
				for (int k = 0; k < 2; k++) s.baseLr[k] = opt.initialLr[k] = opt.initialLr[k] * f;
			}
			if (ended) s.capCycle((long)num("cap"));
		}
		below("SGDR run " + std::to_string(n) + " max LR rel error", err, 1e-12);
		below("SGDR run " + std::to_string(n++) + " T_cur/T_i mismatches", bad, 0);
	}
	const Json& f = r.at("schedule_fixed");
	AdamW opt;
	opt.initialLr[0] = opt.initialLr[1] = f.at("lr").asNumber();
	Schedule s;
	s.tMax = (long)f.at("epochs").asNumber();
	s.start(opt);
	double err = 0;
	for (const auto& row : f.at("rows").items) {
		s.step(opt);
		err = std::max(err, std::fabs(s.lastLr[0] - row.asNumber()));
	}
	below("fixed-epoch cosine max LR abs error", err, 1e-15);
}

static std::string toyDataset() {
	const std::string dir = work + "/toy";
	std::string cmd = "\"" + toyTool + "\" \"" + dir + "\"";
#ifdef _WIN32
	cmd = "\"" + cmd + "\""; // cmd.exe strips the outer pair
#endif
	if (std::system(cmd.c_str()) != 0) throw std::runtime_error("toy dataset tool failed");
	return dir;
}
static Options runOptions(const Json& run, const std::string& dataset, const std::string& dir) {
	// The reference runs were made with the old default widths 4,8; pin them so they still match.
	std::vector<std::string> args = {"--dataset", dataset, "--output", dir + "/m.param.nam", "--checkpoint-dir",
	                                 dir + "/ck", "--threads", "4", "--widths", "4,8"};
	for (const auto& a : run.at("args").items) args.push_back(a.asString());
	return parseOptions(args);
}

static void testSampling() {
	const std::string toy = toyDataset();
	for (const auto& [name, run] : reference().at("runs").members) {
		const Options o = runOptions(run, toy, work);
		const Dataset ds(toy, o.cropLen, o.holdoutFrac, true);
		TorchRng torch((uint64_t)o.seed);
		NumpyRng numpy((uint32_t)o.seed);
		for (const auto& lo : twoTiers(ds.numParams())) initWeights(lo, torch);
		const long repeats = (long)std::ceil(1 / o.valSplit);
		const Split s = groupedRandomSplit(ds.numCombos() * repeats, ds.numCombos(), o.valSplit, (uint64_t)o.seed);
		FixedWindows windows(ds, (uint64_t)o.seed);
		const bool fixed = o.fixedValWindows || !ds.holdoutBlocks().empty();
		std::vector<Crop> got;
		for (size_t epoch = 1; epoch < run.at("metrics").items.size(); epoch++) {
			const auto t = planTrainEpoch(ds, s.train, o.stepsPerEpoch * o.batchSize, torch, numpy);
			got.insert(got.end(), t.begin(), t.end());
			for (const auto& b : planValidation(ds, s.val, o.batchSize, o.valPasses, fixed ? &windows : nullptr, torch,
			                                    numpy))
				got.insert(got.end(), b.begin(), b.end());
		}
		const auto& ref = run.at("crops").items;
		long bad = std::labs((long)got.size() - (long)ref.size());
		for (size_t i = 0; i < std::min(got.size(), ref.size()); i++)
			bad += got[i].combo != (long)ref[i].items[0].asNumber() || got[i].start != (long)ref[i].items[1].asNumber();
		below(name + ": crops differing from param_train (of " + std::to_string(ref.size()) + ")", bad, 0);
		// --focus-combos: half of the crops forced to combination 2, the rest drawn as usual (1 in numCombos)
		Dataset fds(toy, o.cropLen, o.holdoutFrac, true);
		fds.setFocus({2}, 0.5);
		const long items = 6000;
		const auto plan = planTrainEpoch(fds, s.train, items, torch, numpy);
		long hit = 0;
		for (const auto& c : plan) hit += c.combo == 2;
		const double expect = 0.5 + 0.5 / static_cast<double>(ds.numCombos());
		below(name + ": focus draw share off by (percent points)", std::fabs(100.0 * hit / items - 100.0 * expect), 4.0);
	}
}

static void compareJson(const Json& got, const Json& want, const std::string& label) {
	// compare every field except the date and the weights; numbers to a relative tolerance
	int bad = 0, compared = 0;
	std::function<void(const Json&, const Json&, const std::string&)> cmp = [&](const Json& a, const Json& b,
	                                                                            const std::string& path) {
		if (path.find("/date") != std::string::npos) return;
		compared++;
		auto fail = [&] {
			std::printf("     differs: %s  ours %s  param_train %s\n", path.c_str(), a.dump().substr(0, 80).c_str(),
			            b.dump().substr(0, 80).c_str());
			bad++;
		};
		if (a.type != b.type) return fail();
		if (a.type == Json::Number) {
			if (std::fabs(a.number - b.number) > 1e-5 * std::max(1.0, std::fabs(b.number))) fail();
		} else if (a.type == Json::String) {
			if (a.str != b.str) fail();
		} else if (a.type == Json::Array) {
			if (a.items.size() != b.items.size()) return fail();
			for (size_t i = 0; i < a.items.size(); i++) cmp(a.items[i], b.items[i], path + "/" + std::to_string(i));
		} else if (a.type == Json::Object) {
			size_t na = 0;
			for (const auto& [k, v] : a.members) {
				if (k == "weights" && path.find("/model") != std::string::npos) continue;
				na++;
				if (const Json* o = b.find(k)) cmp(v, *o, path + "/" + k);
				else cmp(v, Json(), path + "/" + k);
			}
			if (na != b.members.size()) fail();
		}
	};
	cmp(got, want, "");
	below(label + " fields differing (of " + std::to_string(compared) + ")", bad, 0);
}

static void testExport() {
	const std::string toy = toyDataset();
	const Json& want = reference().at("export");
	const Dataset ds(toy, 4096, 0.1, true);
	Engine e(twoTiers(2), 4);
	const Json got = exportNam(e, fixtureModel(), ds.config, ds.input);
	compareJson(got, want, "export_nam");

	fs::create_directories(work);
	writeFileAtomic(work + "/x.param.nam", got.dump());
	const NamModel m = readNam(work + "/x.param.nam");
	check(m.weights == fixtureModel(), "weights round-trip exactly through the file", 0, 0);

	// --loudness-ref: the container and every submodel carry the widest tier's output RMS (dBFS) at all knobs 0.5, first second skipped
	std::vector<float> ref(48000 * 3);
	for (size_t i = 0; i < ref.size(); i++) ref[i] = 0.3f * std::sin(0.05f * static_cast<float>(i));
	const Json withRef = exportNam(e, fixtureModel(), ds.config, ds.input, ref);
	const auto weights = fixtureModel();
	const auto out = e.render(1, weights[1], ref, std::vector<float>(e.layouts()[0].P, 0.5f));
	double en = 0;
	for (size_t i = 48000; i < out.size(); i++) en += static_cast<double>(out[i]) * out[i];
	const double want_db = 10.0 * std::log10(en / static_cast<double>(out.size() - 48000));
	const double top = withRef.at("metadata").at("loudness").asNumber();
	check(std::fabs(top - want_db) < 2e-3, "loudness metadata is the measured level", top, want_db);
	for (const auto& sub : withRef.at("config").at("submodels").items)
		check(sub.at("model").at("metadata").at("loudness").asNumber() == top, "every submodel carries the same loudness", 0, 0);
	check(got.at("metadata").at("loudness").asNumber() == -18.0, "no reference keeps the -18.0 placeholder", 0, 0);
}

// Ends an open-ended run the way a user does: touch STOP once metrics.csv holds `epochs` rows.
static int trainUntil(const Options& o, long epochs) {
	std::atomic<bool> done{false};
	std::thread watch([&] {
		const fs::path csv = fs::path(o.checkpointDir) / "metrics.csv";
		while (!done) {
			std::error_code ec;
			if (fs::exists(csv, ec) && (long)parseCsv(readFile(csv.string())).size() > epochs) {
				writeFileAtomic((fs::path(o.checkpointDir) / "STOP").string(), "");
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	});
	const int r = train(o);
	done = true;
	watch.join();
	return r;
}

// Exponential decay (--lr-gamma): resume must restore the decay factor, continue the run exactly, and
// accept a new --epochs (the decay does not depend on the length). A different --lr-gamma must be refused.
static void testResumeExponential() {
	const std::string toy = toyDataset();
	auto opts = [&](const std::string& dir, const std::string& resume, long epochs, double gamma) {
		fs::create_directories(dir + "/ck");
		std::vector<std::string> args = {"--dataset", toy, "--output", dir + "/m.param.nam", "--checkpoint-dir",
		                                 dir + "/ck", "--widths", "4,8", "--batch-size", "4", "--crop-len", "4096",
		                                 "--steps-per-epoch", "5", "--seed", "9", "--epochs", std::to_string(epochs),
		                                 "--lr-gamma", std::to_string(gamma), "--stale-epochs", "0"};
		if (!resume.empty()) args.insert(args.end(), {"--resume", resume});
		return parseOptions(args);
	};
	const long N = 6;
	const std::string a = work + "/exp_straight", b = work + "/exp_resumed";
	fs::remove_all(a);
	fs::remove_all(b);
	trainUntil(opts(a, "", 8, 0.9), N);
	fs::create_directories(b + "/ck");
	writeFileAtomic(b + "/ck/STOP", ""); // stop after epoch 1
	train(opts(b, "", 8, 0.9));
	trainUntil(opts(b, b + "/ck/latest.ckpt", 8, 0.9), N);
	const auto ra = parseCsv(readFile(a + "/ck/metrics.csv")), rb = parseCsv(readFile(b + "/ck/metrics.csv"));
	check((long)ra.size() > N && (long)rb.size() > N, "exp: both runs reached the target epoch", (double)rb.size() - 1, N);
	int bad = 0;
	for (long r = 0; r <= N && r < (long)std::min(ra.size(), rb.size()); r++)
		for (size_t c = 0; c < ra[0].size(); c++)
			if (c != 6) bad += ra[r][c] != rb[r][c]; // column 6 is elapsed_s
	below("exp: metrics.csv cells differing after resume", bad, 0);

	// a different --epochs is allowed for an exponential run
	const std::string c = work + "/exp_longer";
	fs::remove_all(c);
	fs::create_directories(c + "/ck");
	writeFileAtomic(c + "/ck/STOP", "");
	train(opts(c, "", 8, 0.9));
	bool threwEpochs = false;
	try {
		trainUntil(opts(c, c + "/ck/latest.ckpt", 20, 0.9), 3);
	} catch (const std::exception& e) {
		threwEpochs = true;
		std::printf("     (%s)\n", e.what());
	}
	check(!threwEpochs, "exp: resume accepts a new --epochs", 0, 0);

	// a different decay factor is refused: the schedule would silently change otherwise
	bool threwGamma = false;
	try {
		train(opts(c, c + "/ck/latest.ckpt", 8, 0.5));
	} catch (const std::exception& e) {
		threwGamma = true;
		std::printf("     (%s)\n", e.what());
	}
	check(threwGamma, "exp: resume refuses a different --lr-gamma", 0, 0);
}

static void testResume() {
	const std::string toy = toyDataset();
	auto options = [&](const std::string& dir, const std::string& resume) {
		fs::create_directories(dir + "/ck");
		std::vector<std::string> args = {"--dataset", toy, "--output", dir + "/m.param.nam", "--checkpoint-dir",
		                                 dir + "/ck", "--widths", "4,8", "--batch-size", "4", "--crop-len", "4096", "--steps-per-epoch",
		                                 "5", "--seed", "9", "--epochs", "0", "--restart-period", "3",
		                                 "--restart-max-period", "6", "--restart-decay", "0.9", "--stale-epochs", "0"};
		if (!resume.empty()) args.insert(args.end(), {"--resume", resume});
		return parseOptions(args);
	};
	const long N = 8; // crosses the cycle end at epoch 3
	const std::string a = work + "/straight", b = work + "/resumed";
	fs::remove_all(a);
	fs::remove_all(b);
	trainUntil(options(a, ""), N);
	fs::create_directories(b + "/ck");
	writeFileAtomic(b + "/ck/STOP", ""); // stop after epoch 1, mid-cycle
	train(options(b, ""));
	trainUntil(options(b, b + "/ck/latest.ckpt"), N);
	const auto ra = parseCsv(readFile(a + "/ck/metrics.csv")), rb = parseCsv(readFile(b + "/ck/metrics.csv"));
	check((long)ra.size() > N && (long)rb.size() > N, "both runs reached the target epoch", (double)rb.size() - 1, N);
	int bad = 0;
	for (long r = 0; r <= N && r < (long)std::min(ra.size(), rb.size()); r++)
		for (size_t c = 0; c < ra[0].size(); c++)
			if (c != 6) bad += ra[r][c] != rb[r][c]; // column 6 is elapsed_s
	below("metrics.csv cells differing after resume", bad, 0);
	// cycle checkpoint written at the first cycle end, identical state in both runs
	const Checkpoint ca = loadCheckpoint(a + "/ck/cycle_3.ckpt"), cb = loadCheckpoint(b + "/ck/cycle_3.ckpt");
	check(ca.model == cb.model && ca.opt.m == cb.opt.m && ca.opt.v == cb.opt.v && ca.numpyRng == cb.numpyRng &&
	          ca.torchRng == cb.torchRng && ca.bestEsr == cb.bestEsr && ca.bestState == cb.bestState,
	      "epoch-3 checkpoints bit-identical", 0, 0);

	// the same with the options that add state: spectral-norm vectors, the knob encoder, odd widths, a frozen tier
	{
		auto extra = [&](const std::string& dir, const std::string& resume) {
			Options o = options(dir, resume);
			o.spectralNorm = true;
			o.condHidden = 3;
			o.widths = {3, 5, 8};
			o.freezeTiers = {"w5"};
			o.knobBoost = {{"Tone", 2.0}};
			o.perTierClip = true;
			o.skipParamSensitivity = o.skipPerComboEsr = true;
			return o;
		};
		const std::string c = work + "/straight_x", d = work + "/resumed_x";
		fs::remove_all(c);
		fs::remove_all(d);
		trainUntil(extra(c, ""), N);
		fs::create_directories(d + "/ck");
		writeFileAtomic(d + "/ck/STOP", "");
		train(extra(d, ""));
		trainUntil(extra(d, d + "/ck/latest.ckpt"), N);
		const Checkpoint x = loadCheckpoint(c + "/ck/cycle_3.ckpt"), y = loadCheckpoint(d + "/ck/cycle_3.ckpt");
		check(x.model == y.model && x.spectral == y.spectral && x.torchRng == y.torchRng && x.bestState == y.bestState,
		      "epoch-3 checkpoints bit-identical (spectral norm, encoder, 3 widths)", 0, 0);
		Options plain = extra(d, d + "/ck/latest.ckpt");
		plain.spectralNorm = false;
		bool threw = false;
		try {
			train(plain);
		} catch (const std::exception&) {
			threw = true;
		}
		check(threw, "refuses resuming a spectral-norm run without --spectral-norm", 0, 0);
	}

	// refusals
	auto refuses = [&](const std::string& what, Options o) {
		bool threw = false;
		try {
			train(o);
		} catch (const std::exception& e) {
			threw = true;
			std::printf("     (%s)\n", e.what());
		}
		check(threw, "refuses " + what, 0, 0);
	};
	Options fixed = options(b, b + "/ck/latest.ckpt");
	fixed.epochs = 20;
	refuses("resuming an open-ended run with fixed --epochs", fixed);
	writeFileAtomic(work + "/bad.ckpt", "not a checkpoint");
	refuses("a file that is not a checkpoint", options(b, work + "/bad.ckpt"));
}

static void testOptions() {
	auto refuses = [](std::vector<std::string> extra) {
		std::vector<std::string> args = {"--dataset", "d", "--output", "o"};
		args.insert(args.end(), extra.begin(), extra.end());
		bool threw = false;
		try {
			parseOptions(args);
		} catch (const std::exception&) {
			threw = true;
		}
		check(threw, "refuses " + extra[0] + (extra.size() > 1 ? " " + extra[1] : ""), 0, 0);
	};
	for (const char* o : {"--lora-rank", "--output-limit", "--no-such-option", "--batch", "--spectral-norm=1"}) refuses({o});
	// the FiLM and activation bounds were removed (2026-12-13, as in param_train.py)
	for (const char* o : {"--gamma-bound", "--beta-bound", "--act-bound"}) refuses({o, "4"});
	refuses({"--widths", "3,40"});
	refuses({"--widths", "0"});
	refuses({"--freeze-tiers", "lite,full"});
	refuses({"--freeze-tiers", "w5"});
	refuses({"--knob-boost", "Gain"});
	refuses({"--init-from", "a", "--resume", "b"});
	refuses({"--cond-hidden", "-2"});
	const Options w = parseOptions({"--dataset", "d", "-o", "m", "--widths", "8,3,5,8", "--knob-boost", " A = 2 ,B=3,"});
	check(w.widths == std::vector<int>({3, 5, 8}) && w.tierLabels() == std::vector<std::string>({"lite", "w5", "full"}),
	      "widths sorted and labelled as param_train", 0, 0);
	check(w.knobBoost.size() == 2 && w.knobBoost[0].first == "A" && w.knobBoost[0].second == 2, "knob boost parsed", 0, 0);
	refuses({"--device", "mps"});
	refuses({"--amp", "bf16"});
	refuses({"--batch-size", "4x"});
	refuses({"--lr"});
	refuses({"--crop-len", "1000"});
	const Options o = parseOptions({"--dataset=d", "-o", "m", "--widths", "8,4", "--device", "cpu", "--amp", "off"});
	check(o.batchSize == 16 && o.cropLen == 44100 && o.epochs == 100 && o.seed == 42, "param_train defaults", 0, 0);
}

static void testRuns() {
	const std::string toy = toyDataset();
	for (const auto& [name, run] : reference().at("runs").members) {
		const std::string dir = work + "/" + name;
		fs::remove_all(dir);
		fs::create_directories(dir);
		Options o = runOptions(run, toy, dir);
		const auto& ref = run.at("metrics").items;
		// the reference run was ended through STOP after 8 epochs at the latest
		const long epochs = (long)ref.size() - 1;
		if (o.epochs == 0) trainUntil(o, epochs);
		else train(o);
		const auto rows = parseCsv(readFile(dir + "/ck/metrics.csv"));
		check((long)rows.size() - 1 >= epochs, name + ": epochs in metrics.csv", (double)rows.size() - 1, (double)epochs);
		bool header = true;
		for (size_t c = 0; c < ref[0].items.size(); c++) header &= rows[0][c] == ref[0].items[c].asString();
		check(header && rows[0].size() == ref[0].items.size(), name + ": metrics.csv header", 0, 0);
		double err[4] = {0, 0, 0, 0};
		int bad = 0;
		for (size_t r = 1; r < std::min<size_t>(rows.size(), ref.size()); r++) {
			for (int c = 1; c <= 4; c++)
				err[c - 1] = std::max(err[c - 1], maxRel(std::stod(rows[r][c]), std::stod(ref[r].items[c].asString())));
			for (size_t c : {size_t(5), size_t(7), size_t(8), size_t(9)}) bad += rows[r][c] != ref[r].items[c].asString();
		}
		const char* col[4] = {"train_loss", "val_loss", "val_esr_w4", "val_esr_w8"};
		for (int c = 0; c < 4; c++) below(name + ": " + col[c] + " max rel difference", err[c], 2e-3);
		below(name + ": lr / cycle / eta_max cells differing", bad, 0);
		for (const char* f : {"/m.param.nam", "/m.best_full.param.nam", "/m.best_lite.param.nam", "/m.optimal.param.nam",
		                      "/ck/latest.ckpt", "/ck/best.ckpt", "/ck/best_lite.ckpt"})
			check(fs::exists(dir + f), name + ": wrote " + (f + 1), 0, 0);
	}
}

static std::vector<Layout> featureLayouts(const Json& c, int P) {
	std::vector<Layout> lo;
	for (const auto& w : c.at("widths").items) lo.emplace_back((int)w.asNumber(), P, (int)c.at("H").asNumber());
	return lo;
}

// widths, the knob encoder and spectral norm: init, output, loss and gradients against PyTorch
static void testFeatures() {
	const Json& meta = reference().at("batch");
	Batch b = fixtureBatch(meta, false);
	b.B = 2;
	b.audio.resize(2 * b.T);
	b.target.resize(2 * b.T);
	b.knobs.resize(4);
	for (const auto& [name, c] : reference().at("features").members) {
		const auto lo = featureLayouts(c, 2);
		const int nt = (int)lo.size();
		TorchRng rng(42);
		std::vector<std::vector<float>> w(nt);
		std::vector<int> order = {0, nt - 1};
		for (int i = 1; i < nt - 1; i++) order.push_back(i);
		for (int i : order) w[i] = initWeights(lo[i], rng);
		std::vector<Spectral> sn(nt);
		const bool spectral = c.at("spectral").boolean;
		if (spectral)
			for (int i = 0; i < nt; i++) sn[i].init(lo[i], w[i], rng);
		// the generator is where torch's is afterwards
		int off = 0;
		for (const auto& v : c.at("next_draw").items) off += (long)(rng.next32() % 1000000) != (long)v.asNumber();
		below(name + ": generator draws differing after init", off, 0);
		std::vector<std::vector<float>> eff(nt), grad;
		for (int i = 0; i < nt; i++) {
			if (spectral) sn[i].iterate(lo[i], w[i]);
			eff[i] = sn[i].apply(lo[i], w[i]);
		}
		Engine e(lo, 3);
		const double total = e.step(eff, b, LossConfig(), grad);
		double ref = 0;
		for (int i = 0; i < nt; i++) {
			const std::string tier = "w" + std::to_string(lo[i].C);
			double m = 0;
			const auto init = f32("feat_" + name + "_init_" + tier);
			check(init.size() == w[i].size(), name + ": weight count " + tier, (double)w[i].size(), (double)init.size());
			for (size_t k = 0; k < std::min(init.size(), w[i].size()); k++)
				m = std::max(m, (double)std::fabs(init[k] - w[i][k]));
			below(name + ": init max abs diff " + tier, m, 1e-6);
			std::vector<float> y;
			e.forward(i, eff[i], b, y);
			below(name + ": output rel L2 " + tier, relL2(y, f32("feat_" + name + "_output_" + tier)), 5e-6);
			sn[i].chain(lo[i], w[i], grad[i]);
			below(name + ": gradient rel L2 " + tier, relL2(grad[i], f32("feat_" + name + "_grad_" + tier)), 5e-5);
			ref += c.at("loss").items[i].asNumber();
		}
		below(name + ": summed loss rel error", maxRel(total, ref), 1e-5);
	}

	// export with the knob encoder: same fields as param_train, and it reads back
	const std::string toy = toyDataset();
	const Dataset ds(toy, 4096, 0.1, true);
	std::vector<Layout> lo = {Layout(4, 2, 6), Layout(8, 2, 6)};
	TorchRng rng(42);
	std::vector<std::vector<float>> w;
	for (const auto& l : lo) w.push_back(initWeights(l, rng));
	Engine e(lo, 4);
	const Json got = exportNam(e, w, ds.config, ds.input);
	compareJson(got, reference().at("export_cond"), "export_nam (cond_encoder)");
	fs::create_directories(work);
	writeFileAtomic(work + "/c.param.nam", got.dump());
	const NamModel m = readNam(work + "/c.param.nam");
	check(m.weights == w && m.layouts[0].H == 6, "cond_encoder weights round-trip exactly through the file", 0, 0);

	// schema 4 (FiLM or activation bounds) was removed: such a file is refused, not read without its bounds
	const std::string text = got.dump();
	for (const auto& [from, to] : {std::pair<std::string, std::string>{"\"schema_version\":3", "\"schema_version\":4"},
	                               {"\"schema_version\":3", "\"schema_version\":3,\"activation_bound\":16"}}) {
		std::string t = text;
		int hits = 0; // one parametric block per width
		for (size_t at = t.find(from); at != std::string::npos; at = t.find(from, at + to.size()), hits++)
			t.replace(at, from.size(), to);
		check(hits == 2, "schema marker found in both submodels of the export", 0, 0);
		writeFileAtomic(work + "/b.param.nam", t);
		bool threw = false;
		try {
			readNam(work + "/b.param.nam");
		} catch (const std::exception&) {
			threw = true;
		}
		check(threw, "refuses a bounded (schema 4) file: " + to, 0, 0);
	}
}

static void testReports() {
	const Json& r = reference().at("reports");
	const std::string toy = toyDataset();
	const Dataset ds(toy, 4096, 0.1, true);
	Engine e(twoTiers(2), 4);
	const auto w = fixtureModel();
	const std::vector<float> clip(ds.input.begin(), ds.input.begin() + std::min<size_t>(ds.input.size(), 48000));
	std::vector<std::string> names;
	for (const auto& n : r.at("names").items) names.push_back(n.asString());
	std::vector<std::vector<double>> knobs;
	for (long c = 0; c < ds.numCombos(); c++) knobs.push_back(ds.knobValues(c));
	for (int i = 0; i < 2; i++) {
		const std::string tier = i ? "w8" : "w4";
		const auto s = paramSensitivity(e, i, w[i], clip);
		double m = 0;
		for (size_t p = 0; p < s.size(); p++) m = std::max(m, maxRel(s[p], r.at("sensitivity").items[i].items[p].asNumber()));
		below("sensitivity max rel error " + tier, m, 1e-5);
		const auto esr = perComboEsr(e, i, w[i], ds);
		std::vector<double> want;
		for (const auto& v : r.at("esr").items[i].items) want.push_back(v.asNumber());
		m = esr.size() == want.size() ? 0 : 1;
		for (size_t c = 0; c < std::min(esr.size(), want.size()); c++) m = std::max(m, maxRel(esr[c], want[c]));
		below("per-combo ESR max rel error " + tier, m, 1e-5);
		// text formats, on param_train's own numbers
		check(perComboSummary(names, knobs, want, tier) == r.at("summary").items[i].asString(), "summary text " + tier, 0, 0);
		check(perComboCsv(names, knobs, want) == r.at("csv").items[i].asString(), "per_combo_esr csv text " + tier, 0, 0);
		check(outputDifference(e, i, w[i], w[i]) == 0, "round-trip difference of identical weights " + tier, 0, 0);
	}
	int bad = 0;
	for (const auto& p : r.at("repr").items) bad += pythonFloat(p.items[0].asNumber()) != p.items[1].asString();
	below("floats formatted unlike Python repr", bad, 0);
}

// whole param_train runs with the optional features: metrics.csv and the guard's messages
static void testFeatureRuns() {
	const std::string toy = toyDataset();
	for (const auto& [name, run] : reference().at("feature_runs").members) {
		const std::string dir = work + "/" + name;
		fs::remove_all(dir);
		auto options = [&](const std::string& tag, const Json& args, const std::string& init) {
			fs::create_directories(dir + "/" + tag);
			// widths pinned to the old two-tier reference; a fixture's own --widths still wins (later flags override)
			std::vector<std::string> a = {"--dataset", toy, "--output", dir + "/" + tag + ".param.nam", "--checkpoint-dir",
			                              dir + "/" + tag, "--threads", "4", "--widths", "4,8"};
			for (const auto& x : args.items) a.push_back(x.asString());
			if (!init.empty()) a.insert(a.end(), {"--init-from", init});
			return parseOptions(a);
		};
		std::string init;
		if (!run.at("source").items.empty()) {
			train(options("source", run.at("source"), ""));
			init = dir + "/source/latest.ckpt";
		}
		const Options o = options("main", run.at("args"), init);
		const auto& ref = run.at("metrics").items;
		const long epochs = (long)ref.size() - 1;
		std::fflush(stderr);
		const std::string logPath = dir + "/stderr.txt";
		const int saved = dup(2);
		FILE* f = std::fopen(logPath.c_str(), "w");
		dup2(fileno(f), 2);
		if (o.epochs == 0) trainUntil(o, epochs);
		else train(o);
		std::fflush(stderr);
		dup2(saved, 2);
		close(saved);
		std::fclose(f);

		const auto rows = parseCsv(readFile(dir + "/main/metrics.csv"));
		check((long)rows.size() - 1 >= epochs, name + ": epochs in metrics.csv", (double)rows.size() - 1, (double)epochs);
		bool header = rows[0].size() == ref[0].items.size();
		for (size_t c = 0; header && c < ref[0].items.size(); c++) header &= rows[0][c] == ref[0].items[c].asString();
		check(header, name + ": metrics.csv header", 0, 0);
		if (!header) continue;
		const size_t lr = std::find(rows[0].begin(), rows[0].end(), "lr") - rows[0].begin();
		double err = 0;
		int bad = 0;
		for (size_t r = 1; r < std::min<size_t>(rows.size(), ref.size()); r++) {
			for (size_t c = 1; c < rows[0].size(); c++) {
				if (c == lr + 1) continue; // elapsed_s
				const std::string want = ref[r].items[c].asString();
				if (c >= lr) bad += rows[r][c] != want;
				else if (want == "nan" || want == "inf") bad += rows[r][c].find(want) == std::string::npos;
				else err = std::max(err, maxRel(std::stod(rows[r][c]), std::stod(want)));
			}
		}
		// a warm start continues from this trainer's own source run; spectral norm amplifies that small difference
		below(name + ": loss / ESR max rel difference", err, name == "initspectral" ? 1e-2 : 5e-3);
		below(name + ": lr / cycle / eta_max / nan cells differing", bad, 0);

		std::vector<std::string> guard;
		std::istringstream log(readFile(logPath));
		for (std::string line; std::getline(log, line);) {
			if (!line.empty() && line.back() == '\r') line.pop_back(); // stderr is in text mode on Windows
			const size_t at = line.find_first_not_of(' ');
			if (at != std::string::npos && (line.compare(at, 9, "[rollback") == 0 || line.compare(at, 7, "[guard]") == 0))
				guard.push_back(line.substr(at));
		}
		// ESR values in the messages carry four digits and may differ in the last one: compare the rest
		auto words = [](std::string s) {
			static const std::regex number(R"((val ESR|vs best) [^,; ]+)");
			return std::regex_replace(s, number, "$1 #");
		};
		const auto& want = run.at("guard").items;
		int differ = std::abs((int)want.size() - (int)guard.size());
		for (size_t i = 0; i < std::min(want.size(), guard.size()); i++)
			if (words(guard[i]) != words(want[i].asString())) {
				differ++;
				std::printf("     ours  %s\n     torch %s\n", guard[i].c_str(), want[i].asString().c_str());
			}
		below(name + ": guard messages differing (of " + std::to_string(want.size()) + ")", differ, 0);
	}
}

// Rollback budget: with --rollback-reset-epochs N the budget is the rollbacks since the last N healthy epochs, so a run that
// recovers between divergences gets it back; without it the budget is the run's total.
static void testGuardBudget() {
	for (long reset : {0L, 3L}) {
		DivergenceGuard g;
		g.factor = 5; g.maxRollbacks = 2; g.patience = 1; g.snapEpoch = 0; g.resetAfter = reset;
		const std::vector<double> best = {0.05}, bad = {1.0}, good = {0.05};
		std::vector<int> b;
		auto diverge = [&] { const bool r = g.shouldRollback(bad, best, b); if (r && g.canRollback()) g.rolledBack(); return r; };
		diverge(); diverge();                                      // two rollbacks: the budget of 2 is spent
		check(!g.canRollback(), reset ? "reset: spent after 2 rollbacks" : "total: spent after 2 rollbacks", g.used(), 2);
		for (int e = 0; e < 3; e++) { g.shouldRollback(good, best, b); g.calmEpoch(); }   // three healthy epochs
		check(g.canRollback() == (reset > 0), reset ? "reset: budget back after 3 healthy epochs" : "total: no budget back",
		      g.used(), 2);
		check(g.rollbacks == 2, "total count kept for the logs", g.rollbacks, 2);
	}
}

// --best-gate-*: scans watch the badly scored combinations and a new best is refused while one is out of bounds; the export gate
// logs one verdict per candidate. Both write to the event file.
static void testBestGate() {
	const std::string toy = toyDataset(), dir = work + "/best_gate";
	fs::remove_all(dir);
	fs::create_directories(dir + "/ck");
	auto opts = parseOptions({"--dataset", toy, "--output", dir + "/m.param.nam", "--checkpoint-dir", dir + "/ck", "--log-csv",
	                          dir + "/ck/metrics.csv", "--threads", "2", "--widths", "8", "--batch-size", "8", "--crop-len", "8192",
	                          "--holdout-frac", "0.2", "--steps-per-epoch", "10", "--epochs", "6", "--rollback-factor", "5",
	                          "--best-gate-factor", "1.2", "--best-gate-scan-every", "2", "--best-gate-warmup", "1", "--best-gate-lr-relax", "3", "--best-gate-give-up", "2", "--gate-energy-floor", "0.01", "--export-gate-factor", "1.2",
	                          "--export-gate-keep", "2", "--focus-combos", "0,1", "--focus-fraction", "0.5"});
	train(opts);
	const std::string ev = readFile(dir + "/ck/metrics_events.csv");
	check(ev.find("watch_scan") != std::string::npos, "best gate: scan events logged", 1, 1);
	check(ev.find("export_gate_") != std::string::npos, "export gate: verdicts logged", 1, 1);
	// focus draws: 50% of crops from combinations 0 and 1 (the run completes; the draw itself is checked in the sampler below)

	// give-up: a gate no combination can satisfy (factor 1e-6 on a watched combination) refuses, then lifts after 2 refusals
	const std::string dir2 = work + "/best_gate_giveup";
	fs::remove_all(dir2);
	fs::create_directories(dir2 + "/ck");
	auto opts2 = parseOptions({"--dataset", toy, "--output", dir2 + "/m.param.nam", "--checkpoint-dir", dir2 + "/ck", "--log-csv",
	                           dir2 + "/ck/metrics.csv", "--threads", "2", "--widths", "8", "--batch-size", "8", "--crop-len", "8192",
	                           "--holdout-frac", "0.2", "--steps-per-epoch", "10", "--epochs", "10", "--best-gate-factor", "1e-6",
	                           "--rollback-factor", "5", "--watch-combos", "0", "--best-gate-give-up", "2"});
	train(opts2);
	const std::string ev2 = readFile(dir2 + "/ck/metrics_events.csv");
	check(ev2.find("best_rejected") != std::string::npos, "give-up: a refusal is logged first", 1, 1);
	check(ev2.find("best_gate_lifted") != std::string::npos, "give-up: the gate lifts after the refusals", 1, 1);
}

static void testAlign() {
	uint32_t seed = 7;
	const auto noise = [&](size_t n) {
		std::vector<float> v(n);
		for (auto& s : v) s = static_cast<float>((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.f - 1.f;
		return v;
	};
	const std::vector<float> x = noise(200000);
	// a distorting device with a low-pass after it
	std::vector<float> y(x.size());
	float state = 0;
	for (size_t i = 0; i < x.size(); i++) y[i] = state += 0.3f * (std::tanh(5 * x[i]) - state);
	for (long d : {0L, 700L, -700L, 9000L}) {
		std::vector<float> z = y;
		if (d > 0) z.insert(z.begin(), static_cast<size_t>(d), 0.f);
		else z.erase(z.begin(), z.begin() - d);
		const auto lag = estimateLag(x, z);
		check(lag && std::labs(*lag - d) <= 1, "lag of " + std::to_string(d) + " found",
		      lag ? static_cast<double>(*lag) : 0, static_cast<double>(d));
	}
	check(!estimateLag(x, noise(x.size())), "no lag for unrelated signals", 0, 0);
	check(!estimateLag(noise(1000), noise(1000)), "no lag for a very short signal", 0, 0);
}


// --scan: the peaks it writes are the peaks of a continuous render through the DC blocker, per corner and window; the batched
// renderMany is render() per corner; a non-finite output makes its window and every later one infinite.
static std::vector<float> readNpyF32(const std::string& path, std::vector<long>& shape) {
	const std::string raw = readFile(path);
	check(raw.size() > 10 && raw.compare(0, 6, "\x93NUMPY") == 0, "npy magic", 0, 0);
	const size_t hlen = static_cast<unsigned char>(raw[8]) | (static_cast<unsigned char>(raw[9]) << 8);
	const std::string hdr = raw.substr(10, hlen);
	check(hdr.find("'<f4'") != std::string::npos && hdr.find("False") != std::string::npos, "npy is little-endian float32, C order", 0, 0);
	check((10 + hlen) % 64 == 0, "npy header is 64-byte aligned", 0, 0);
	shape.clear();
	std::stringstream s(hdr.substr(hdr.find('(') + 1, hdr.find(')') - hdr.find('(') - 1));
	std::string cell;
	while (std::getline(s, cell, ',')) if (cell.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stol(cell));
	std::vector<float> v((raw.size() - 10 - hlen) / sizeof(float));
	std::memcpy(v.data(), raw.data() + 10 + hlen, v.size() * sizeof(float));
	return v;
}

static void testScan() {
	const std::string toy = toyDataset();
	const Dataset ds(toy, 4096, 0.1, true);
	Engine e(twoTiers(2), 4);
	const std::string nam = work + "/scan.param.nam", wav = work + "/scan.wav", csv = work + "/scan_corners.csv", npy = work + "/scan.npy";
	writeFileAtomic(nam, exportNam(e, fixtureModel(), ds.config, ds.input).dump());
	const int rate = 48000;
	std::vector<float> clip(rate * 12);
	for (size_t i = 0; i < clip.size(); i++)
		clip[i] = 0.6f * std::sin(2.f * 3.14159265f * (50.f + 0.002f * static_cast<float>(i)) * static_cast<float>(i) / rate);
	writeWavFloat(wav, clip, rate);
	writeFileAtomic(csv, "a,b\n0.1,0.9\n0.5,0.5\n1,1\n");
	auto run = [&](std::vector<std::string> extra) {
		std::vector<std::string> args = {"--scan", nam, "--clip", wav, "--corners", csv, "--out", npy, "--chunk-s", "2", "--threads", "4"};
		args.insert(args.end(), extra.begin(), extra.end());
		check(scan(parseOptions(args)) == 0, "scan returns 0", 0, 0);
	};
	run({});
	std::vector<long> shape;
	const auto got = readNpyF32(npy, shape);
	check(shape == std::vector<long>({2, 3, 6}), "shape is [tiers, corners, windows]", static_cast<double>(shape.size()), 3);

	const auto w = fixtureModel();
	const std::vector<std::vector<float>> corners = {{0.1f, 0.9f}, {0.5f, 0.5f}, {1.f, 1.f}};
	for (int tier = 0; tier < 2; tier++) {
		const auto many = e.renderMany(tier, w[tier], clip, corners);
		for (size_t c = 0; c < corners.size(); c++) {
			const auto one = e.render(tier, w[tier], clip, corners[c]);
			double worst = 0;
			for (size_t i = 0; i < one.size(); i++) worst = std::max(worst, static_cast<double>(std::fabs(one[i] - many[c][i])));
			check(worst < 1e-5, "renderMany is render() per corner", worst, 1e-5);
		}
		const auto want = windowPeaks(many, 2 * rate, rate, true);
		for (size_t c = 0; c < corners.size(); c++)
			for (int wi = 0; wi < 6; wi++) {
				const float g = got[(tier * 3 + c) * 6 + wi];
				check(std::fabs(g - want[c][wi]) <= 1e-5 * std::max(1.f, want[c][wi]), "peak equals the DC-blocked render's window peak", g, want[c][wi]);
				// independent recomputation of the blocker for the first window
				if (wi == 0) {
					std::vector<double> y(many[c].begin(), many[c].begin() + 2 * rate);
					const double a = 1.0 - 2.0 * 3.14159265358979323846 * 20.0 / rate;
					double px = 0, py = 0, m = 0;
					for (double v : y) { py = v - px + a * py; px = v; m = std::max(m, std::fabs(py)); }
					check(std::fabs(g - m) <= 1e-5 * std::max(1.0, m), "first window matches an independent blocker", g, m);
				}
			}
	}
	run({"--no-dc-block"});
	const auto raw = readNpyF32(npy, shape);
	const auto rawWant = windowPeaks(e.renderMany(1, w[1], clip, corners), 2 * rate, rate, false);
	check(std::fabs(raw[(1 * 3 + 2) * 6 + 3] - rawWant[2][3]) < 1e-5, "--no-dc-block gives the raw peaks", raw[(1 * 3 + 2) * 6 + 3], rawWant[2][3]);
	check(raw != got, "the DC blocker changes the peaks", 0, 0);

#ifdef PNAM_WITH_GPU
	// the Vulkan engine gives the same peaks as the CPU one (float rounding only); skipped where there is no Vulkan device
	try {
		Engine g(twoTiers(2), 4, true);
		for (int tier = 0; tier < 2; tier++) {
			const auto cpu = windowPeaks(e.renderMany(tier, w[tier], clip, corners), 2 * rate, rate, true);
			const auto gpu = windowPeaks(g.renderMany(tier, w[tier], clip, corners), 2 * rate, rate, true);
			for (size_t c = 0; c < corners.size(); c++)
				for (int wi = 0; wi < 6; wi++)
					check(std::fabs(cpu[c][wi] - gpu[c][wi]) <= 1e-4 * std::max(1.f, cpu[c][wi]), "Vulkan peaks equal the CPU peaks", gpu[c][wi], cpu[c][wi]);
		}
		run({"--device", "vulkan"});
		const auto viaGpu = readNpyF32(npy, shape);
		double worst = 0;
		for (size_t i = 0; i < viaGpu.size(); i++) worst = std::max(worst, static_cast<double>(std::fabs(viaGpu[i] - got[i])));
		check(worst < 1e-4, "--scan --device vulkan equals the CPU scan", worst, 1e-4);
		// the device reduction: batches smaller than a corner's blocks (the blocker's state crosses submissions), the rms,
		// no blocker, and a non-finite sample, each against the CPU scan
		auto cmp = [&](std::vector<std::string> extra, const char* what) {
			run(extra);
			const auto cpuRes = readNpyF32(npy, shape);
			extra.push_back("--device");
			extra.push_back("vulkan");
			run(extra);
			const auto gpuRes = readNpyF32(npy, shape);
			double worst2 = 0;
			for (size_t i = 0; i < cpuRes.size(); i++) {
				if (std::isinf(cpuRes[i]) || std::isinf(gpuRes[i])) { check(cpuRes[i] == gpuRes[i], std::string(what) + ": infinity agrees", gpuRes[i], cpuRes[i]); continue; }
				worst2 = std::max(worst2, static_cast<double>(std::fabs(cpuRes[i] - gpuRes[i])) / std::max(1.0, static_cast<double>(std::fabs(cpuRes[i]))));
			}
			check(worst2 < 1e-4, std::string("Vulkan scan equals the CPU scan: ") + what, worst2, 1e-4);
		};
		cmp({"--batch", "5"}, "batches of 5 examples");
		cmp({"--batch", "1"}, "one example per submission");
		cmp({"--stat", "rms", "--batch", "7"}, "rms");
		cmp({"--no-dc-block", "--batch", "4"}, "no DC blocker");
		{
			std::vector<float> nanClip = clip;
			nanClip[static_cast<size_t>(4.5 * rate)] = std::numeric_limits<float>::quiet_NaN();
			writeWavFloat(wav, nanClip, rate);
			cmp({"--batch", "6"}, "a NaN in the clip");
			writeWavFloat(wav, clip, rate);
		}
	} catch (const std::exception& ex) {
		// only a missing device skips the check; any other failure (a shader that does not load, a Vulkan error) is a failure
		if (std::string(ex.what()).find("no Vulkan") != std::string::npos)
			std::printf("note: GPU scan check skipped (%s)\n", ex.what());
		else
			check(false, "the Vulkan scan runs", 0, 0), std::printf("  %s\n", ex.what());
	}
#endif

	// corners processed in groups give the same file
	run({"--corner-group", "2"});
	check(readNpyF32(npy, shape) == got, "--corner-group does not change the peaks", 0, 0);
	// --stat rms: the window's root mean square of the blocked render
	run({"--stat", "rms"});
	const auto rmsGot = readNpyF32(npy, shape);
	{
		const auto renders = e.renderMany(1, w[1], clip, corners);
		const auto want = windowPeaks(renders, 2 * rate, rate, true, "rms");
		std::vector<double> y(renders[2].begin(), renders[2].begin() + 2 * rate);
		const double a = 1.0 - 2.0 * 3.14159265358979323846 * 20.0 / rate;
		double px = 0, py = 0, sum = 0;
		for (double v : y) { py = v - px + a * py; px = v; sum += py * py; }
		const double ind = std::sqrt(sum / (2.0 * rate));
		check(std::fabs(want[2][0] - ind) <= 1e-5 * std::max(1.0, ind), "rms equals an independent computation", want[2][0], ind);
		check(std::fabs(rmsGot[(1 * 3 + 2) * 6 + 0] - want[2][0]) <= 1e-5 * std::max(1.f, want[2][0]), "--stat rms writes the rms", rmsGot[(1 * 3 + 2) * 6], want[2][0]);
		check(rmsGot[(1 * 3 + 2) * 6] <= got[(1 * 3 + 2) * 6], "rms is not above the peak", rmsGot[(1 * 3 + 2) * 6], got[(1 * 3 + 2) * 6]);
	}
	// a non-finite sample in window 1 (4.5 s): window 0 is finite, windows 1.. are infinite through the blocker
	std::vector<float> bad = clip;
	bad[static_cast<size_t>(4.5 * rate)] = std::numeric_limits<float>::quiet_NaN();
	writeWavFloat(wav, bad, rate);
	run({});
	const auto inf = readNpyF32(npy, shape);
	for (int tier = 0; tier < 2; tier++)
		for (int c = 0; c < 3; c++) {
			check(std::isfinite(inf[(tier * 3 + c) * 6 + 0]) && std::isfinite(inf[(tier * 3 + c) * 6 + 1]), "windows before the NaN stay finite", 0, 0);
			for (int wi = 2; wi < 6; wi++)
				check(std::isinf(inf[(tier * 3 + c) * 6 + wi]), "a window with a non-finite output is +inf", inf[(tier * 3 + c) * 6 + wi], 0);
		}

	// the corners file is checked
	writeFileAtomic(csv, "0.1,0.9,0.5\n");
	bool threw = false;
	try { run({}); } catch (const std::exception&) { threw = true; }
	check(threw, "a corner with the wrong number of values is refused", 0, 0);
	threw = false;
	try { parseOptions({"--scan", nam, "--clip", wav}); } catch (const std::exception&) { threw = true; }
	check(threw, "--scan without --corners and --out is refused", 0, 0);
}

int main(int argc, char** argv) {
	if (argc < 5) {
		std::fprintf(stderr, "usage: pnam-tests GROUP FIXTURES TOY_TOOL WORK\n");
		return 2;
	}
	const std::string group = argv[1];
	fixtures = argv[2];
	toyTool = argv[3];
	work = argv[4];
	const std::map<std::string, void (*)()> groups = {
	    {"model", testModel}, {"loss", testLoss},           {"init", testInit},     {"rng", testRng},
	    {"features", testFeatures}, {"reports", testReports}, {"feature_runs", testFeatureRuns},
	    {"optim", testOptim}, {"schedule", testSchedule}, {"plateau", testPlateau},   {"sampling", testSampling},
	    {"export", testExport}, {"runs", testRuns},         {"resume", testResume}, {"resume-exp", testResumeExponential}, {"options", testOptions},
	    {"align", testAlign}, {"guard", testGuardBudget}, {"bestgate", testBestGate}, {"scan", testScan}};
	try {
		const auto g = groups.find(group);
		if (g == groups.end()) throw std::runtime_error("unknown group " + group);
		fs::create_directories(work);
		g->second();
	} catch (const std::exception& e) {
		std::printf("FAIL exception: %s\n", e.what());
		return 1;
	}
	std::printf("%d check(s), %d failure(s)\n", checks, failures);
	if (!checks) return 1;
	return failures ? 1 : 0;
}
