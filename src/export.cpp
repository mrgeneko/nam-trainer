// SPDX-License-Identifier: MIT
#include "export.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace pnam {

namespace {
std::pair<Layout, std::vector<float>> parseStaticModel(const Json& nam, const std::string& path);
} // namespace

namespace {

bool isTruthy(const Json* j) { return j && !j->isNull() && !(j->type == Json::String && j->str.empty()); }

// The circuit file recorded in config.json: "schx" (what parametric-nam writes), or "input_level_file" (v0.1.0 name)
const Json* inputLevelFile(const Json& config) {
	const Json* p = config.find("schx");
	return isTruthy(p) ? p : config.find("input_level_file");
}

// volts that a digital 1.0 maps to at the circuit input, from the circuit file; 0 = unknown
double inputV0dbfs(const Json* circuit) {
	if (!isTruthy(circuit) || circuit->type != Json::String) return 0;
	std::filesystem::path path(circuit->str);
	std::string ext = path.extension().string();
	std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
	try {
		if (ext == ".acmod" || ext == ".cir" || ext == ".net" || ext == ".sp" || ext == ".asc") {
			if (ext != ".acmod") path.replace_extension(".acmod");
			const Json doc = Json::parse(readFile(path.string()));
			const Json* c = doc.find("circuit");
			const Json* in = (c ? *c : doc).find("input");
			const Json* v = in && in->type == Json::Object ? in->find("v0dbfs") : nullptr;
			return v && !v->isNull() ? v->asNumber() : 0;
		}
		const std::string xml = readFile(path.string());
		const std::regex component(R"(<Component\b[^>]*>)"), type(R"re(\b_Type="([^"]*)")re"),
		    v0(R"re(\bV0dBFS="\s*([^"\s]+))re");
		for (std::sregex_iterator it(xml.begin(), xml.end(), component), end; it != end; ++it) {
			const std::string tag = it->str();
			std::smatch m;
			if (!std::regex_search(tag, m, type) || m[1].str().find("Circuit.Input") == std::string::npos) continue;
			if (!std::regex_search(tag, m, v0)) return 0;
			return std::stod(m[1].str());
		}
	} catch (const std::exception&) {
		return 0; // the field is omitted rather than exported wrong
	}
	return 0;
}

} // namespace


// Output RMS in dBFS of tier `tier` on `ref` at the given knob values; -18.0 (the placeholder) when there is no usable clip.
static double measureLoudness(Engine& engine, const std::vector<std::vector<float>>& weights, size_t tier,
                              const std::vector<float>& ref, const std::vector<float>& knobs) {
	constexpr size_t kWarmup = 48000;
	if (ref.size() <= kWarmup + 4800) return -18.0;
	const auto out = engine.render(static_cast<int>(tier), weights[tier], ref, knobs);
	double e = 0;
	for (size_t i = kWarmup; i < out.size(); i++) e += static_cast<double>(out[i]) * out[i];
	e /= static_cast<double>(out.size() - kWarmup);
	return e > 0 ? std::round(10.0 * std::log10(e) * 1000.0) / 1000.0 : -18.0;
}

Json exportNam(Engine& engine, const std::vector<std::vector<float>>& weights, const Json& config,
               const std::vector<float>& input, const std::vector<float>& loudnessRef) {
	const auto& layouts = engine.layouts();
	const int sampleRate = 48000;
	const int P = layouts[0].P;

	Json inputLevel;
	if (const Json* o = config.find("input_level_dbu"); o && !o->isNull()) inputLevel = Json(o->asNumber());
	else if (const double v = inputV0dbfs(inputLevelFile(config)); v != 0)
		inputLevel = Json(20.0 * std::log10((v / std::sqrt(2.0)) / 0.7746));

	const Json* paramMap = config.find("param_map");
	const Json* bounds = config.find("bounds");
	const Json* defaults = config.find("defaults");
	const Json* steps = config.find("steps");
	auto lookup = [](const Json* obj, const std::string& k) -> const Json* {
		return obj && obj->type == Json::Object ? obj->find(k) : nullptr;
	};
	Json paramDefs = Json::array();
	for (const auto& k : config.at("knobs").items) {
		const std::string name = k.asString();
		double lo = 0, hi = 1;
		if (const Json* b = lookup(bounds, name)) {
			lo = b->items.at(0).asNumber();
			hi = b->items.at(1).asNumber();
		}
		const Json* d = lookup(defaults, name);
		const double dflt = d && !d->isNull() ? d->asNumber() : std::nearbyint((lo + hi) / 2 * 1e4) / 1e4;
		std::string shown = name;
		if (const Json* m = lookup(paramMap, name)) shown = m->asString();
		const auto a = shown.find_first_not_of(" \t\r\n"), z = shown.find_last_not_of(" \t\r\n");
		shown = a == std::string::npos ? "" : shown.substr(a, z - a + 1);
		Json e = Json::object();
		e.set("name", Json(shown)).set("min", Json(lo)).set("max", Json(hi)).set("default", Json(dflt));
		const Json* s = lookup(steps, name);
		const long ns = s && !s->isNull() ? static_cast<long>(s->asNumber()) : 0;
		if (ns >= 2) e.set("steps", Json(ns));
		paramDefs.push(e);
	}

	const std::time_t t = std::time(nullptr);
	const std::tm now = *std::localtime(&t);

	const std::vector<float> clip(input.begin(), input.begin() + std::min<size_t>(input.size(), sampleRate * 10));
	const std::vector<float> mid(P, 0.5f);
	const double loudnessDb = measureLoudness(engine, weights, layouts.size() - 1, loudnessRef, mid);

	std::vector<Json> subs;
	for (size_t i = 0; i < layouts.size(); i++) {
		double gain = 1.0;
		if (!clip.empty()) {
			const auto out = engine.render(static_cast<int>(i), weights[i], clip, mid);
			double e = 0;
			for (float v : out) e += static_cast<double>(v) * v;
			const float rms = static_cast<float>(std::sqrt(e / static_cast<double>(out.size())));
			if (rms > 1e-8) gain = std::pow(10.0, -18.0 / 20.0) / rms;
		}
		Json w = Json::array();
		for (float v : weights[i]) w.push(Json(static_cast<double>(v)));
		const double headScale = weights[i].back();

		Json films = Json::array();
		for (int l = 0; l < NL; l++) films.push(Json("layer_" + std::to_string(l)));
		Json par = Json::object();
		const int H = layouts[i].H;
		// Same type string and schema as param_train.py: 3 with the knob encoder, 1 without.
		par.set("type", std::string("film") + (H ? "+cond" : ""));
		par.set("schema_version", H ? 3 : 1);
		par.set("condition_size", P).set("head_mode", "skip");
		par.set("film_layers", films).set("parameters", paramDefs);
		if (H) {
			Json enc = Json::object();
			enc.set("hidden", H).set("depth", 2).set("hidden_activation", "silu").set("output_activation", "tanh");
			enc.set("output", "concat").set("cond_size", P + H);
			par.set("cond_encoder", enc);
		}
		Json cfg = Json::object();
		cfg.set("layers", layouts[i].C).set("head_scale", Json(headScale)).set("parametric", par);

		Json date = Json::object();
		date.set("year", now.tm_year + 1900).set("month", now.tm_mon + 1).set("day", now.tm_mday);
		date.set("hour", now.tm_hour).set("minute", now.tm_min).set("second", now.tm_sec);
		Json meta = Json::object();
		auto add = [&](const char* key, const Json& v) {
			if (isTruthy(&v)) meta.set(key, v);
		};
		auto get = [&](const char* key, const Json& dflt) {
			const Json* j = config.find(key);
			return j ? *j : dflt;
		};
		add("date", date);
		add("loudness", Json(loudnessDb));
		add("gain", Json(gain));
		add("input_level_dbu", inputLevel);
		add("name", get("name", get("circuit", Json(""))));
		add("modeled_by", get("modeled_by", Json("")));
		add("gear_make", get("gear_make", Json("")));
		add("gear_model", get("gear_model", get("circuit", Json(""))));
		add("gear_type", get("gear_type", Json("amp")));
		add("tone_type", get("tone_type", Json("")));

		Json sub = Json::object();
		sub.set("version", "0.7.0").set("architecture", "ParametricWaveNet").set("config", cfg);
		sub.set("weights", w).set("metadata", meta).set("sample_rate", sampleRate);
		subs.push_back(std::move(sub));
	}

	Json list = Json::array();
	const size_t n = subs.size();
	for (size_t i = 0; i < n; i++) {
		Json e = Json::object();
		e.set("max_value", Json(std::nearbyint(static_cast<double>(i + 1) / n * 1e6) / 1e6)).set("model", subs[i]);
		list.push(e);
	}
	const Json& fullMeta = subs.back().at("metadata");
	Json meta = Json::object();
	for (const auto& m : fullMeta.members)
		if (m.first != "gain") meta.set(m.first, m.second);
	meta.set("gain", fullMeta.at("gain"));
	Json cfg = Json::object();
	cfg.set("submodels", list);
	Json nam = Json::object();
	nam.set("version", "0.7.0").set("architecture", "SlimmableContainer").set("config", cfg);
	nam.set("weights", Json::array()).set("metadata", meta).set("sample_rate", sampleRate);
	return nam;
}

std::string namVariant(const std::string& output, const std::string& tag) {
	const std::filesystem::path p(output);
	const std::string name = p.filename().string(), suffix = ".param.nam";
	std::string result;
	if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
		result = name.substr(0, name.size() - suffix.size()) + "." + tag + suffix;
	else
		result = p.stem().string() + "_" + tag + p.extension().string();
	return (p.parent_path() / result).string();
}

NamModel readNam(const std::string& path) {
	const Json nam = Json::parse(readFile(path));
	if (nam.at("architecture").asString() == "WaveNet") return readStaticNam(path);
	if (nam.at("architecture").asString() != "SlimmableContainer")
		throw std::runtime_error(path + ": only SlimmableContainer files are supported");
	NamModel m;
	for (const auto& s : nam.at("config").at("submodels").items) {
		const Json& model = s.at("model");
		if (model.at("architecture").asString() == "WaveNet") {
			auto [slo, sw] = parseStaticModel(model, path);
			m.layouts.push_back(slo);
			m.weights.push_back(std::move(sw));
			continue;
		}
		const Json& cfg = model.at("config");
		const Json& par = cfg.at("parametric");
		int H = 0;
		const Json* enc = par.find("cond_encoder");
		if (enc) {
			H = static_cast<int>(enc->at("hidden").asNumber());
			if (enc->at("depth").asNumber() != 2)
				throw std::runtime_error(path + ": only a depth-2 cond_encoder is supported");
		}
		const int schema = static_cast<int>(par.at("schema_version").asNumber());
		if (schema == 4 || par.find("film_bound") || par.find("activation_bound"))
			throw std::runtime_error(path + ": a schema 4 model (FiLM or activation bounds); the bounds were removed "
			                                "(2026-12-13), and its weights compute something else without them");
		const std::string wantType = std::string("film") + (enc ? "+cond" : "");
		const int wantSchema = enc ? 3 : 1;
		if (schema != wantSchema || par.at("head_mode").asString() != "skip" || par.at("type").asString() != wantType)
			throw std::runtime_error(path + ": only FiLM skip-head models (schema 1, or 3 with cond_encoder) are "
			                                "supported");
		const int C = static_cast<int>(cfg.at("layers").asNumber());
		const int P = static_cast<int>(par.at("condition_size").asNumber());
		const Layout lo(C, P, H);
		std::vector<float> w;
		for (const auto& v : model.at("weights").items) w.push_back(static_cast<float>(v.asNumber()));
		if (w.size() != lo.total) throw std::runtime_error(path + ": wrong weight count");
		if (m.layouts.empty())
			for (const auto& p : par.at("parameters").items) {
				m.paramNames.push_back(p.at("name").asString());
				m.paramDefaults.push_back(p.at("default").asNumber());
			}
		m.layouts.push_back(lo);
		m.weights.push_back(std::move(w));
	}
	if (m.layouts.empty()) throw std::runtime_error(path + ": no submodels");
	return m;
}

namespace {

Json filmOff() {
	Json j = Json::object();
	j.set("active", Json(false)).set("shift", Json(true)).set("groups", Json(1));
	return j;
}

// tensors that a static file carries: the layout's, without each layer's FiLM weights and bias
std::vector<std::pair<size_t, size_t>> staticTensors(const Layout& lo) {
	std::vector<std::pair<size_t, size_t>> t;
	for (const auto& e : lo.tensors()) {
		bool film = false;
		for (int l = 0; l < NL; l++) film |= e.first == lo.l[l].film || e.first == lo.l[l].filmb;
		if (!film) t.push_back(e);
	}
	return t;
}

} // namespace

std::vector<float> staticWeights(const Layout& lo, const std::vector<float>& w) {
	if (lo.P != 0) throw std::runtime_error("a static model has no knobs");
	std::vector<float> f = w;
	const int C = lo.C;
	for (int l = 0; l < NL; l++) {
		const auto& o = lo.l[l];
		const size_t K = KERNEL[l];
		for (int c = 0; c < C; c++) {
			const float g = w[o.filmb + c], b = w[o.filmb + C + c];
			for (size_t i = 0; i < static_cast<size_t>(C) * K; i++) f[o.conv + c * C * K + i] *= g;
			f[o.convb + c] = g * w[o.convb + c] + b;
			f[o.mix + c] *= g;
		}
	}
	std::vector<float> out;
	for (const auto& [off, n] : staticTensors(lo)) out.insert(out.end(), f.begin() + off, f.begin() + off + n);
	return out;
}

Json exportStaticNam(Engine& engine, const std::vector<std::vector<float>>& weights, const Json& config,
                     const std::vector<float>& input) {
	const auto& layouts = engine.layouts();
	if (layouts[0].P != 0) throw std::runtime_error("a static export needs no knobs");
	const int sampleRate = 48000;

	Json inputLevel;
	if (const Json* o = config.find("input_level_dbu"); o && !o->isNull()) inputLevel = Json(o->asNumber());
	else if (const double v = inputV0dbfs(inputLevelFile(config)); v != 0)
		inputLevel = Json(20.0 * std::log10((v / std::sqrt(2.0)) / 0.7746));

	const std::vector<float> clip(input.begin(), input.begin() + std::min<size_t>(input.size(), sampleRate * 10));
	auto build = [&](size_t tier) {
	const Layout& lo = layouts[tier];
	double gain = 1.0;
	if (!clip.empty()) {
		const auto out = engine.render(static_cast<int>(tier), weights[tier], clip, {});
		double e = 0;
		for (float v : out) e += static_cast<double>(v) * v;
		const float rms = static_cast<float>(std::sqrt(e / static_cast<double>(out.size())));
		if (rms > 1e-8) gain = std::pow(10.0, -18.0 / 20.0) / rms;
	}

	Json w = Json::array();
	for (float v : staticWeights(lo, weights[tier])) w.push(Json(static_cast<double>(v)));
	const double headScale = weights[tier].back();

	Json kernels = Json::array(), dilations = Json::array(), acts = Json::array(), gating = Json::array(), second = Json::array();
	for (int l = 0; l < NL; l++) {
		kernels.push(Json(KERNEL[l]));
		dilations.push(Json(DILATION[l]));
		Json a = Json::object();
		a.set("type", Json("LeakyReLU")).set("negative_slope", Json(0.01));
		acts.push(a);
		gating.push(Json("none"));
		second.push(Json());
	}
	Json head = Json::object();
	head.set("out_channels", Json(1)).set("kernel_size", Json(HEAD_KERNEL)).set("bias", Json(true));
	Json head1 = Json::object();
	head1.set("active", Json(false)).set("out_channels", Json(1)).set("groups", Json(1));
	Json l1 = Json::object();
	l1.set("active", Json(true)).set("groups", Json(1));
	Json layer = Json::object();
	layer.set("input_size", Json(1)).set("condition_size", Json(1)).set("head", head).set("channels", Json(lo.C));
	layer.set("kernel_sizes", kernels).set("dilations", dilations).set("activation", acts).set("bottleneck", Json(lo.C));
	layer.set("head1x1", head1).set("layer1x1", l1).set("groups_input", Json(1)).set("groups_input_mixin", Json(1));
	for (const char* k : {"conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
	                      "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film"})
		layer.set(k, filmOff());
	layer.set("gating_mode", gating).set("secondary_activation", second).set("slimmable", Json());
	Json layers = Json::array();
	layers.push(layer);
	Json cfg = Json::object();
	cfg.set("layers", layers).set("head", Json()).set("head_scale", Json(headScale));

	const std::time_t t = std::time(nullptr);
	const std::tm now = *std::localtime(&t);
	Json date = Json::object();
	date.set("year", now.tm_year + 1900).set("month", now.tm_mon + 1).set("day", now.tm_mday);
	date.set("hour", now.tm_hour).set("minute", now.tm_min).set("second", now.tm_sec);
	Json meta = Json::object();
	auto add = [&](const char* key, const Json& v) {
		if (isTruthy(&v)) meta.set(key, v);
	};
	auto get = [&](const char* key, const Json& dflt) {
		const Json* j = config.find(key);
		return j ? *j : dflt;
	};
	add("date", date);
	add("loudness", Json(-18.0));
	add("gain", Json(gain));
	add("input_level_dbu", inputLevel);
	add("name", get("name", get("circuit", Json(""))));
	add("modeled_by", get("modeled_by", Json("")));
	add("gear_make", get("gear_make", Json("")));
	add("gear_model", get("gear_model", get("circuit", Json(""))));
	add("gear_type", get("gear_type", Json("amp")));
	add("tone_type", get("tone_type", Json("")));

	Json nam = Json::object();
	nam.set("version", "0.7.0").set("metadata", meta).set("architecture", "WaveNet").set("config", cfg);
	nam.set("sample_rate", sampleRate).set("weights", w);
	return nam;
	};

	std::vector<Json> subs;
	for (size_t i = 0; i < layouts.size(); i++) subs.push_back(build(i));
	if (subs.size() == 1) return subs[0];
	// several widths: a SlimmableContainer of WaveNets, as the parametric export does
	Json list = Json::array();
	const size_t n = subs.size();
	for (size_t i = 0; i < n; i++) {
		Json e = Json::object();
		e.set("max_value", Json(std::nearbyint(static_cast<double>(i + 1) / n * 1e6) / 1e6)).set("model", subs[i]);
		list.push(e);
	}
	Json meta = Json::object();
	for (const auto& m : subs.back().at("metadata").members)
		if (m.first != "gain") meta.set(m.first, m.second);
	meta.set("gain", subs.back().at("metadata").at("gain"));
	Json cfg = Json::object();
	cfg.set("submodels", list);
	Json nam = Json::object();
	nam.set("version", "0.7.0").set("architecture", "SlimmableContainer").set("config", cfg);
	nam.set("weights", Json::array()).set("metadata", meta).set("sample_rate", sampleRate);
	return nam;
}

namespace {

// one plain WaveNet model of this trainer's architecture -> its zero-knob layout and weights (FiLM scale 1, shift 0)
std::pair<Layout, std::vector<float>> parseStaticModel(const Json& nam, const std::string& path) {
	if (nam.at("architecture").asString() != "WaveNet") throw std::runtime_error(path + ": not a WaveNet model");
	const Json& cfg = nam.at("config");
	if (cfg.at("layers").items.size() != 1 || !cfg.at("head").isNull())
		throw std::runtime_error(path + ": only a single layer array with no extra head is supported");
	const Json& L = cfg.at("layers").items[0];
	auto fail = [&](const char* what) { throw std::runtime_error(path + ": unsupported " + what + " (this trainer's architecture only)"); };
	const int C = static_cast<int>(L.at("channels").asNumber());
	if (C < 1 || C > MAX_CHANNELS) fail("channel count");
	if (static_cast<int>(L.at("bottleneck").asNumber()) != C) fail("bottleneck");
	if (L.at("kernel_sizes").items.size() != NL || L.at("dilations").items.size() != NL) fail("layer count");
	for (int l = 0; l < NL; l++) {
		if (static_cast<int>(L.at("kernel_sizes").items[l].asNumber()) != KERNEL[l] ||
		    static_cast<int>(L.at("dilations").items[l].asNumber()) != DILATION[l])
			fail("kernel or dilation");
		const Json& a = L.at("activation").items.at(l);
		if (a.at("type").asString() != "LeakyReLU" || std::fabs(a.at("negative_slope").asNumber() - 0.01) > 1e-12)
			fail("activation");
		if (L.at("gating_mode").items.at(l).asString() != "none") fail("gating");
	}
	const Json& h = L.at("head");
	if (static_cast<int>(h.at("kernel_size").asNumber()) != HEAD_KERNEL || !h.at("bias").boolean ||
	    static_cast<int>(h.at("out_channels").asNumber()) != 1)
		fail("head");
	if (L.at("head1x1").at("active").boolean || !L.at("layer1x1").at("active").boolean) fail("1x1 convolutions");
	for (const char* k : {"conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
	                      "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film"})
		if (L.at(k).at("active").boolean) fail("FiLM");
	if (L.at("groups_input").asNumber() != 1 || L.at("groups_input_mixin").asNumber() != 1) fail("grouped convolutions");

	const Layout lo(C, 0, 0);
	std::vector<float> src;
	for (const auto& v : nam.at("weights").items) src.push_back(static_cast<float>(v.asNumber()));
	const auto tensors = staticTensors(lo);
	size_t n = 0;
	for (const auto& e : tensors) n += e.second;
	if (src.size() != n) throw std::runtime_error(path + ": wrong weight count");
	std::vector<float> w(lo.total, 0.f);
	size_t at = 0;
	for (const auto& [off, len] : tensors) {
		std::copy(src.begin() + at, src.begin() + at + len, w.begin() + off);
		at += len;
	}
	for (int l = 0; l < NL; l++) {
		std::fill(w.begin() + lo.l[l].filmb, w.begin() + lo.l[l].filmb + C, 1.f);
		std::fill(w.begin() + lo.l[l].filmb + C, w.begin() + lo.l[l].filmb + 2 * C, 0.f);
	}
	return {lo, std::move(w)};
}

} // namespace

NamModel readStaticNam(const std::string& path) {
	const Json nam = Json::parse(readFile(path));
	NamModel m;
	auto [lo, w] = parseStaticModel(nam, path);
	m.layouts.push_back(lo);
	m.weights.push_back(std::move(w));
	return m;
}

} // namespace pnam
