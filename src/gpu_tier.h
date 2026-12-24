// SPDX-License-Identifier: MIT
// Vulkan implementation of pnam::Tier: the whole forward and backward pass of a batch of examples on the GPU, with
// the same results as the CPU tier (tier_interleaved.inc). The loss is still the CPU callback. Control path (knob
// encoder and FiLM Linears), input and gradient mapping run on the host, as they are tiny.
#pragma once
#include <functional>
#include <memory>
#include <vector>

#include "model.h"

namespace pnam::gpu {

// True when a Vulkan compute device is present and the shaders can be loaded from $PNAM_GPU_SHADERS.
bool available();

// Throws if the GPU is not available. Layout and length as for makeTier. capacity: most examples per batch.
std::unique_ptr<Tier> makeGpuTier(const Layout& lo, size_t T, size_t capacity = 1);

// Training steps (stepBatch, stepTogether) of tiers with an even channel count keep their activations and the
// gradients flowing back in half precision when on (default off): about half the memory traffic, results within
// about 1-2% of float32 in the gradient (see docs/vulkan-mlp-film-plan.md, round 8). Forward passes without a
// backward (validation) stay float32. A step whose gradient overflows half precision is redone in float32.
void setHalfTraining(bool on);
bool halfTraining();

// Several GPU tiers (from makeGpuTier) over the same B examples in one submission per pass, recorded so that the
// tiers share each barrier: small tiers alone leave most of the GPU idle. Results as each tier's stepBatch and
// forwardBatch.
struct StepJob {
	Tier* tier;
	const float* w;
	float* grad; // accumulates, as in stepBatch
};
// called once with every job's outputs y[k] (B examples) to fill dy[k]
using MultiLossFn = std::function<void(const std::vector<const float*>& y, const std::vector<float*>& dy)>;
void stepTogether(const std::vector<StepJob>& jobs, long B, const float* audio, const float* knobs, long P,
                  const MultiLossFn& loss);
// The same step with the loss on the GPU: forward, loss and backward in one submission, no output readback or dy
// upload. target: B examples of T samples (e * T); the tiers' outputs are the T samples after `lead` of each example
// (tier length lead + T). Returns the loss summed over the tiers and examples, as the MultiLossFn path adds it.
struct LossSpec {
	bool mse = false;
	float preEmph = 0.85f, floor = 0.05f, mrstftWeight = 0.1f; // as LossConfig
	// A step split into sub-batches gives each the whole batch's size and mean (pre-emphasised) target energy, which the
	// loss divides by: batchTotal (0: the examples of the call) and meanEnergy (<= 0: computed on the device).
	long batchTotal = 0;
	double meanEnergy = -1;
};
// How many examples of length T one step of this tier takes at most: its activations are one device buffer, which
// holds at most the device's buffer limit (4 GiB on RADV).
long maxExamples(const Layout& lo, size_t T);
double stepTogetherGpuLoss(const std::vector<StepJob>& jobs, long B, const float* audio, const float* knobs, long P,
                           long lead, long T, const float* target, const LossSpec& spec);
struct ForwardJob {
	Tier* tier;
	const float* w;
	float* y; // B examples
};
void forwardTogether(const std::vector<ForwardJob>& jobs, long B, const float* audio, const float* knobs, long P);
// forwardTogether with the loss computed on the device too (validation): B <= 64 examples of lead + T samples,
// targets [B][T], as stepTogetherGpuLoss; also fills each job's y. Returns each tier's loss (the examples' sum, each
// divided as spec says: spec.batchTotal / meanEnergy when the call is a part of a larger batch).
std::vector<double> forwardTogetherGpuLoss(const std::vector<ForwardJob>& jobs, long B, const float* audio, const float* knobs,
                                           long P, long lead, long T, const float* target, const LossSpec& spec);

// The gate scan (pnam-train --scan --device vulkan): renders `n` samples of `clip` through the model once per knob vector
// (zero state at the clip's start, exact for the blocks after it, as Engine::render) in blocks of `block` samples, many
// examples per submission on an inference-only arena, and reduces on the device: per granule of `granule` samples
// (block % granule == 0) the largest |y| and the sum of y^2 of the output after the product's 20 Hz DC blocker (a = its
// coefficient; dcBlock false: the raw output), +inf for both where a sample is not finite. segMax/segSumsq[corner * S + g],
// g over granules from the clip's start, S = ceil(n / block) * block / granule. batch: examples per submission (0: as the
// device holds).
void scan(const Layout& lo, const float* w, const float* clip, long n, const std::vector<std::vector<float>>& knobs, long block,
          long granule, bool dcBlock, double a, long batch, std::vector<float>& segMax, std::vector<float>& segSumsq);

} // namespace pnam::gpu
