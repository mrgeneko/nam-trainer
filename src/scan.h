// SPDX-License-Identifier: MIT
// pnam-train --scan: forward only, no dataset, no optimizer. The gates' inference engine (the pipeline repo's docs/gpu-gate-inference-plan.md).
//
//   pnam-train --scan MODEL.param.nam --clip CLIP.wav --corners CORNERS.csv --out PEAKS.npy [--chunk-s 5] [--device vulkan]
//
// CLIP is a 48 kHz wav, already high-passed and scaled to the device's level (the Python side keeps that logic). CORNERS is a
// csv with one knob setting per row, the model's parameters in order, 0..1; a first row whose cells are not numbers is a header.
// Every corner is rendered once through the whole clip (zero state at the start, exact blocks with their receptive field after
// that, as Engine::render) and then through the product's 20 Hz one-pole DC blocker, y[n] = x[n] - x[n-1] + a y[n-1],
// a = 1 - 2 pi 20 / rate, zero state; --no-dc-block skips it. The output is the raw model output, before any exported loudness
// scaling, like scan_film_runaway.py --peaks-out.
//
// PEAKS.npy: float32, shape [tiers, corners, windows], tiers in the container's order (ascending width). Window w of a corner is
// max |y| over samples [w*chunk, (w+1)*chunk), chunk = round(chunk-s * rate), and there are floor(samples / chunk) windows, as
// core_infer.window_peaks. --device vulkan renders on an inference-only arena (the layers share their activation buffers, so a
// batch holds about 10x more examples), uploads the clip once, and reduces on the device: the DC blocker and the per-granule
// max |y| and sum y^2 (src/gpu_shaders/scan_stats.comp), so only 2 floats per granule (at most 4096 samples) come back (--batch N: examples per
// submission, default as many as fit). --stat rms writes each window's RMS instead of its peak (level_gate.py). A non-finite output sample makes its window, and every later window of that corner, +inf.
#pragma once
#include <string>
#include <vector>

#include "engine.h"
#include "options.h"

namespace pnam {

// the 20 Hz DC blocker over y, in place, in double precision
void dcBlock(std::vector<double>& y, int rate);

// peaks[corner][window] of one tier's renders (renders[corner] = the model's output over the whole clip)
// stat "peak": max |y| of the window; "rms": its root mean square (linear, not dB). Non-finite output is +inf either way.
std::vector<std::vector<float>> windowPeaks(const std::vector<std::vector<float>>& renders, long chunk, int rate, bool dcBlocked,
                                            const std::string& stat = "peak");

// the corners csv; throws on a row of the wrong width
std::vector<std::vector<float>> readCorners(const std::string& path, long params);

// float32 .npy (version 1.0, C order) of the given shape
void writeNpy(const std::string& path, const std::vector<float>& data, const std::vector<long>& shape);

int scan(const Options& opt);

} // namespace pnam
