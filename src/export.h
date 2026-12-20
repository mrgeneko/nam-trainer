// SPDX-License-Identifier: MIT
// .param.nam: a SlimmableContainer of ParametricWaveNet submodels, as param_train.export_nam writes it.
#pragma once
#include <string>
#include <vector>

#include "engine.h"
#include "json.h"

namespace pnam {

// loudnessRef: a mono reference clip (48 kHz). When given, the container's `loudness` metadata is the widest tier's output RMS in
// dBFS at all knobs 0.5 on that clip (first second skipped); otherwise it stays the -18.0 placeholder.
Json exportNam(Engine& engine, const std::vector<std::vector<float>>& weights, const Json& datasetConfig,
               const std::vector<float>& input, const std::vector<float>& loudnessRef = {});

// Static (zero-knob) models: a plain WaveNet .nam, as the official trainer writes it. The per-layer FiLM constants
// (scale and shift, which with no knobs are plain parameters) are folded into the layer's conv weights, bias and input
// mix, so the file has no FiLM and loads in a stock plugin. weights[0] is the single tier.
Json exportStaticNam(Engine& engine, const std::vector<std::vector<float>>& weights, const Json& datasetConfig,
                     const std::vector<float>& input);
// the folded weights in the file's order (the layout's tensors without the FiLM ones)
std::vector<float> staticWeights(const Layout& lo, const std::vector<float>& w);

// model.param.nam + "best_lite" -> model.best_lite.param.nam
std::string namVariant(const std::string& output, const std::string& tag);

struct NamModel {
	std::vector<Layout> layouts;            // ascending width
	std::vector<std::vector<float>> weights;
	std::vector<std::string> paramNames;
	std::vector<double> paramDefaults;
};
// reads containers of skip-head models, schema_version 1 or 3 (knob encoder), and static WaveNet files of this
// architecture (one layout with no knobs; FiLM scale 1 and shift 0)
NamModel readNam(const std::string& path);
NamModel readStaticNam(const std::string& path);

} // namespace pnam
