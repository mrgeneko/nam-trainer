// SPDX-License-Identifier: MIT
// ParametricA2 (param_train.py): 23 dilated layers with FiLM knob conditioning and a causal skip head.
// All weights of one tier live in a flat float vector in ParametricA2.export_weights() order.
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace pnam {

constexpr int NL = 23;
constexpr int HEAD_KERNEL = 16;
constexpr int MAX_CHANNELS = 32;
constexpr int KERNEL[NL] = {6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};
constexpr int DILATION[NL] = {1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};

// Samples of history one output sample depends on, including the head.
int historyLength();

struct Layout {
	int C = 0, P = 0; // channels, knob count
	int H = 0, D = 0; // --cond-hidden units (0 = none) and the width FiLM sees, P + H
	// Soft bounds (export schema 4); they carry no weights. gammaBound G: 0 = off, G > 0 keeps gamma inside
	// (1-G, 1+G) with 1 + G*tanh((raw-1)/G), G < 0 is the positive-only sigmoid form. betaBound B > 0: B*tanh(raw/B).
	// actBound S > 0: the pre-activation after FiLM becomes S*tanh(h/S). Same formulas as param_train.py.
	float gammaBound = 0, betaBound = 0, actBound = 0;
	size_t enc1 = 0, enc1b = 0, enc2 = 0, enc2b = 0; // knob encoder: two Linears, first in the export order
	size_t rech = 0, head = 0, total = 0;
	struct Layer { size_t conv = 0, convb = 0, mix = 0, l1 = 0, l1b = 0, film = 0, filmb = 0; } l[NL];
	Layout() = default;
	Layout(int channels, int numParams, int condHidden = 0, float gammaBound = 0, float betaBound = 0, float actBound = 0);
	// [offset, size) of each tensor, export order
	std::vector<std::pair<size_t, size_t>> tensors() const;
	// true for FiLM and encoder weights and biases (the boosted learning-rate group)
	std::vector<char> filmMask() const;
	// false for the last layer's l1x1, which never receives a gradient
	std::vector<char> trainableMask() const;
	static inline float headScaleInit = 1.f;
	static inline bool freezeHeadScale = false; // --head-scale: the output scale is a constant, as in the official trainer
};

// Given the model output y[0..T), returns the example's loss; if dy is non-null writes d(loss)/dy.
using LossFn = std::function<double(const float* y, float* dy)>;
// Batch loss: y and dy hold all B examples, [B][length()]. The callback fills dy for every example (and keeps the
// losses itself), so the caller can spread the examples over its threads.
using BatchLossFn = std::function<void(const float* y, float* dy)>;

// Per-thread working state of one tier for a fixed segment length. Zero history before the segment.
class Tier {
public:
	virtual ~Tier() = default;
	virtual size_t length() const = 0;
	// forward only
	virtual void forward(const float* weights, const float* audio, const float* knobs, float* y) = 0;
	// forward + backward; adds d(loss)/d(weights) into grad (export order); y (optional) receives the output
	virtual double step(const float* weights, const float* audio, const float* knobs, const LossFn& loss,
	                    float* grad, float* y) = 0;
	// Batched forward over B examples of length(): example e has audio[e*length()] and knobs[e*P], and its output goes
	// to y[e*length()]. The default runs the examples one at a time; the GPU tier runs them together.
	virtual void forwardBatch(long B, const float* weights, const float* audio, const float* knobs, long P, float* y) {
		const long N = static_cast<long>(length());
		for (long e = 0; e < B; e++) forward(weights, audio + e * N, knobs + e * P, y + e * N);
	}
	// Batched forward + backward over B examples of length(): example e has audio[e*length()] and knobs[e*P].
	// loss(y, dy) is called once with every example's output; grad accumulates over the batch. The default runs the
	// examples one at a time (forward, the batch loss, then each step replaying its dy); the GPU tier runs them
	// together.
	virtual void stepBatch(long B, const float* weights, const float* audio, const float* knobs, long P,
	                       const BatchLossFn& loss, float* grad) {
		const long N = static_cast<long>(length());
		std::vector<float> y(static_cast<size_t>(B * N)), dy(y.size());
		for (long e = 0; e < B; e++) forward(weights, audio + e * N, knobs + e * P, &y[e * N]);
		loss(y.data(), dy.data());
		for (long e = 0; e < B; e++)
			step(weights, audio + e * N, knobs + e * P,
			     [&](const float*, float* d) {
				     for (long t = 0; t < N; t++) d[t] = dy[e * N + t];
				     return 0.0;
			     },
			     grad, nullptr);
	}
};

// 1 to MAX_CHANNELS channels; 4, 8, 16 and 32 use the kernels at their own width
std::unique_ptr<Tier> makeTier(const Layout& lo, size_t T);

} // namespace pnam
