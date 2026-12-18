// SPDX-License-Identifier: MIT
// Vulkan implementation of pnam::Tier: the whole forward and backward pass of a batch of examples on the GPU, with
// the same results as the CPU tier (tier_interleaved.inc). The loss is still the CPU callback. Control path (knob
// encoder and FiLM Linears with their bounds), input and gradient mapping run on the host, as they are tiny.
#pragma once
#include <memory>

#include "model.h"

namespace pnam::gpu {

// True when a Vulkan compute device is present and the shaders can be loaded from $PNAM_GPU_SHADERS.
bool available();

// Throws if the GPU is not available. Layout and length as for makeTier. capacity: most examples per batch.
std::unique_ptr<Tier> makeGpuTier(const Layout& lo, size_t T, size_t capacity = 1);

} // namespace pnam::gpu
