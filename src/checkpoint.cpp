// SPDX-License-Identifier: MIT
#include "checkpoint.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace pnam {

namespace {
constexpr char MAGIC[8] = {'P', 'N', 'A', 'M', 'C', 'K', 'P', '1'};

void putBlob(std::string& s, const Weights& w) {
	for (const auto& v : w) s.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}
Json pair(const double* v) { return Json::array().push(Json(v[0])).push(Json(v[1])); }
void getPair(const Json& j, double* v) {
	v[0] = j.items.at(0).asNumber();
	v[1] = j.items.at(1).asNumber();
}
} // namespace

void saveCheckpoint(const std::string& path, const Checkpoint& c) {
	Json h = Json::object();
	h.set("epoch", Json(c.epoch)).set("num_params", Json(c.numParams));
	Json widths = Json::array(), best = Json::array(), has = Json::array();
	for (int w : c.widths) widths.push(Json(w));
	for (double e : c.bestEsr) best.push(Json(e));
	for (const auto& s : c.bestState) has.push(Json(!s.empty()));
	h.set("widths", widths).set("best_esr", best).set("has_best_state", has).set("cond_hidden", c.condHidden);
	Json sizes = Json::array();
	for (const auto& s : c.spectral) sizes.push(Json(static_cast<long>(s.size())));
	h.set("spectral_sizes", sizes);
	Json o = Json::object();
	o.set("lr", pair(c.opt.lr)).set("initial_lr", pair(c.opt.initialLr)).set("steps", Json(c.opt.steps));
	h.set("optimizer", o);
	Json s = Json::object();
	s.set("open_ended", Json(c.sched.openEnded)).set("t0", Json(c.sched.t0)).set("t_mult", Json(c.sched.tMult));
	s.set("t_max", Json(c.sched.tMax)).set("t_cur", Json(c.sched.tCur)).set("t_i", Json(c.sched.tI));
	s.set("last_epoch", Json(c.sched.lastEpoch)).set("base_lr", pair(c.sched.baseLr));
	s.set("last_lr", pair(c.sched.lastLr));
	s.set("gamma", Json(c.sched.gamma)); // --lr-gamma; absent in checkpoints written before it was saved (cosine runs)
	h.set("scheduler", s);
	h.set("torch_rng", Json(c.torchRng)).set("numpy_rng", Json(c.numpyRng));
	h.set("capture_chain", c.captureChain).set("args", c.args);
	const std::string header = h.dump();
	std::string out(MAGIC, 8);
	const uint64_t n = header.size();
	out.append(reinterpret_cast<const char*>(&n), 8);
	out += header;
	putBlob(out, c.model);
	putBlob(out, c.opt.m);
	putBlob(out, c.opt.v);
	for (const auto& st : c.bestState)
		if (!st.empty()) putBlob(out, st);
	putBlob(out, c.spectral);
	writeFileAtomic(path, out);
}

Checkpoint loadCheckpoint(const std::string& path) {
	const std::string data = readFile(path);
	auto fail = [&](const char* why) { return std::runtime_error(path + ": " + why); };
	if (data.size() < 16 || std::memcmp(data.data(), MAGIC, 8))
		throw fail("not a checkpoint of this trainer (torch .pt files cannot be read)");
	uint64_t n;
	std::memcpy(&n, data.data() + 8, 8);
	if (n > data.size() - 16) throw fail("truncated");
	const Json h = Json::parse(data.substr(16, n));
	size_t pos = 16 + n;
	Checkpoint c;
	c.epoch = static_cast<long>(h.at("epoch").asNumber());
	c.numParams = static_cast<int>(h.at("num_params").asNumber());
	if (const Json* j = h.find("cond_hidden")) c.condHidden = static_cast<int>(j->asNumber());
	// The FiLM and activation bounds were removed (2026-12-13). Older files carry the fields, at 0 unless the run
	// used them; the weights of a bounded run compute something else without the bound, so refuse those.
	for (const char* k : {"gamma_bound", "beta_bound", "act_bound"})
		if (const Json* j = h.find(k); j && j->asNumber() != 0)
			throw std::runtime_error(path + ": trained with " + k + " = " + j->dump() +
			                         "; the FiLM and activation bounds were removed, so this checkpoint cannot be used");
	std::vector<Layout> lo;
	for (const auto& w : h.at("widths").items) {
		c.widths.push_back(static_cast<int>(w.asNumber()));
		lo.emplace_back(c.widths.back(), c.numParams, c.condHidden);
	}
	auto getBlob = [&](Weights& w) {
		w.clear();
		for (const auto& l : lo) {
			if (l.total * sizeof(float) > data.size() - pos) throw fail("truncated");
			w.emplace_back(l.total);
			std::memcpy(w.back().data(), data.data() + pos, l.total * sizeof(float));
			pos += l.total * sizeof(float);
		}
	};
	for (const auto& e : h.at("best_esr").items) c.bestEsr.push_back(e.asNumber());
	const Json& o = h.at("optimizer");
	getPair(o.at("lr"), c.opt.lr);
	getPair(o.at("initial_lr"), c.opt.initialLr);
	c.opt.steps = static_cast<long>(o.at("steps").asNumber());
	const Json& s = h.at("scheduler");
	c.sched.openEnded = s.at("open_ended").boolean;
	c.sched.t0 = static_cast<long>(s.at("t0").asNumber());
	c.sched.tMult = static_cast<long>(s.at("t_mult").asNumber());
	c.sched.tMax = static_cast<long>(s.at("t_max").asNumber());
	c.sched.tCur = static_cast<long>(s.at("t_cur").asNumber());
	c.sched.tI = static_cast<long>(s.at("t_i").asNumber());
	c.sched.lastEpoch = static_cast<long>(s.at("last_epoch").asNumber());
	getPair(s.at("base_lr"), c.sched.baseLr);
	getPair(s.at("last_lr"), c.sched.lastLr);
	if (const Json* g = s.find("gamma")) c.sched.gamma = g->asNumber();
	c.torchRng = h.at("torch_rng").asString();
	c.numpyRng = h.at("numpy_rng").asString();
	c.captureChain = h.at("capture_chain");
	c.args = h.at("args");
	getBlob(c.model);
	getBlob(c.opt.m);
	getBlob(c.opt.v);
	for (const auto& present : h.at("has_best_state").items) {
		c.bestState.emplace_back();
		if (present.boolean) getBlob(c.bestState.back());
	}
	if (const Json* sizes = h.find("spectral_sizes"))
		for (const auto& j : sizes->items) {
			const size_t k = static_cast<size_t>(j.asNumber());
			if (k * sizeof(float) > data.size() - pos) throw fail("truncated");
			c.spectral.emplace_back(k);
			std::memcpy(c.spectral.back().data(), data.data() + pos, k * sizeof(float));
			pos += k * sizeof(float);
		}
	if (pos != data.size()) throw fail("unexpected trailing data");
	return c;
}

} // namespace pnam
