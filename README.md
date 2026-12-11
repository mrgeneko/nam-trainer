# parametric-nam-cpu-trainer

A standalone C++ command-line trainer for the parametric NAM model (A2 + FiLM knob conditioning) that
parametric-nam's `param_train.py` trains with PyTorch. It runs on the CPU and needs neither Python nor PyTorch.

It reads the same dataset folder (`sweep.wav`, `outputs.npy`, `params.csv`, `config.json`) and writes the same
`.param.nam` files (every width of `--widths`, default 8, in one SlimmableContainer), the same `metrics.csv`
and the same end-of-run reports.

It also trains ordinary static NAM models (one amp or pedal at one setting); see "Static models" below.

Status: early. See "Not implemented" and "Differences" below.

## Download

Release builds are made by `.github/workflows/build.yml` for Linux x86-64, macOS arm64 (13 or later) and Windows
x86-64. The x86-64 builds need AVX2 and FMA. A tag `v*` collects them into a draft release.

## Build

CMake 3.20+ and a C++20 compiler with GCC vector extensions (GCC 12+, Clang, Apple Clang).

    cmake -S . -B build
    cmake --build build -j
    ctest --test-dir build --output-on-failure

SIMD is selected **at build time**, not at run time:

| Option | Effect |
|---|---|
| `-DPNAM_NATIVE=ON` (default) | `-march=native` (x86-64) / `-mcpu=native` (arm64). The binary may not run on other CPUs. |
| `-DPNAM_NATIVE=OFF` | x86-64: `-mavx2 -mfma` (AVX2 and FMA are required); arm64: baseline NEON. |
| `-DPNAM_AVX512=ON` | x86-64: 16-wide AVX-512 kernels. Not yet tested. |

Platforms: macOS arm64 (NEON), Linux x86-64 (AVX2) and Windows x86-64 pass the tests. On Windows build with Clang
(MSYS2 CLANG64, as the workflow does): MinGW GCC can misalign AVX values on the stack, and MSVC is rejected (no vector
extensions). Windows has only been run by the automated tests, and paths with non-ASCII characters are untested there.
Little-endian hosts only. `-DPNAM_STATIC=ON` links the runtime into the binaries (Linux, Windows).

`pnam-train --version` prints the version and the commit it was built from (`-dirty`: with local changes); please
include it in bug reports.

## Use

    build/pnam-train --dataset path/to/dataset --output model.param.nam --checkpoint-dir ck \
        --epochs 0 --batch-size 64 --crop-len 48000

Options have param_train.py's names and defaults (`--help` lists them). Of the additions, `--threads N` (default: all
logical CPUs) does not change the result. The best count depends on the machine, especially one with
efficiency cores, so try a few. The epoch line on the console ends with the training time per step. Stop any run with
`touch ck/STOP`, Ctrl-C or SIGTERM: it finishes the epoch and exports the best weights. A second signal ends the process
at once. A stopped fixed-length run resumes with the same `--epochs`.

Written during training: `model.best_full.param.nam`, `model.best_lite.param.nam`, `model.optimal.param.nam`; at the
end `model.param.nam` (each width's best-epoch weights). In the checkpoint directory: `metrics.csv`, `latest.ckpt`,
`best.ckpt`, `best_lite.ckpt`, `cycle_<epoch>.ckpt`. With more than two widths there are also `best_w<N>` files for the
middle ones. Resume with the same options plus `--resume ck/latest.ckpt`.

### Static models

    build/pnam-train --static --dataset path/to/folder --output model.nam --checkpoint-dir ck \
        --epochs 100 --batch-size 16 --crop-len 8192 --grid-sampling --steps-per-epoch 65

The folder holds `input.wav` (or `sweep.wav`) and `target.wav`, the same audio before and after the device, at 48 kHz
and sample-aligned (`--static-delay N` corrects a target that lags by N samples). The trainer estimates the delay from
the two files and warns, with a value to try, if the target leads by more than 8 samples or lags by more than 32. It
never shifts anything by itself: a microphone distance or a filter can be a real part of the device. An optional
`config.json` gives `name` and `gear_*`. `--steps-per-epoch` of about `samples / (crop_len x batch_size)` makes an epoch one pass over the
recording (65 for three minutes). The output is a standard NAM file: one width writes a WaveNet, several (default 3,8)
a SlimmableContainer.

Validation takes eight pieces spread over the recording, so its ESR is not directly comparable with a trainer that
holds out the end. In one comparison with `nam-full` (one circuit, six seeds each, 100 epochs, scored on audio neither
trained on) the two were on par: ESR 0.0090 here against 0.0096 at 8 channels, and 0.0326 against 0.0320 at 3 channels.
Other circuits have not been compared.

### Progress for other programs

`--progress json` writes one JSON object per line to stdout; the text for people stays on stderr. Non-finite numbers are
`null`, and per-width lists are in `--widths` order.

| `event` | Fields |
|---|---|
| `start` | `static`, `epochs` (`null` if open-ended), `start_epoch`, `steps_per_epoch`, `widths` |
| `step` (every 10 steps) | `epoch`, `step`, `loss` |
| `epoch` | `epoch`, `epochs`, `train_loss`, `val_loss`, `esr`, `best_esr`, `new_best`, `lr`, `elapsed_s`, `eta_s` |
| `done` | `output`, `stopped`, `epoch`, `best_esr` |
| `error` (exit code 1) | `message` |

After training it prints, as param_train does, the parameter sensitivity of every width, the per-combination ESR
(summary on the console, `per_combo_esr_w<N>.csv` in the checkpoint directory) and an export round-trip check.
`--skip-param-sensitivity` and `--skip-per-combo-esr` turn the first two off.

`build/pnam-render model.param.nam in.wav out.wav [--tier N] [--params 0.5,0.7]` runs an exported file; `N` is the
channel width.

### Optional features

As in param_train.py: `--widths` (default 8; any list of widths from 1 to 32), `--cond-hidden`, `--spectral-norm`,
`--gamma-bound`, `--beta-bound`, `--act-bound` (soft bounds, below),
`--knob-boost`, `--per-tier-clip`, `--skip-nonfinite-grad`, the `--rollback-*` options with `--max-rollbacks`,
`--init-from` (a `.ckpt` of this program) and `--freeze-tiers`.

- Widths of 4, 8, 16 and 32 have kernels of their own width. Any other width runs in the next larger one with the
  extra channels held at zero, so it costs about as much as that width. 4 and 8 are unaffected.
- `--cond-hidden` files are parametric `schema_version` 3 (`film+cond`). parametric-nam's Python loaders read them;
  the C++ players of the NeuralAmpModelerCore fork accept schema_version 1 only and refuse such a file.
- Other widths and `--spectral-norm` runs write ordinary schema_version 1 files.
- The divergence guard's snapshot and counters are not stored in checkpoints (nor are they in param_train).

Quick end-to-end check on a tiny synthetic dataset (a few seconds):

    ctest --test-dir build -R end_to_end --output-on-failure

`tools/check_export.py` (developer tool) loads an exported 4/8 file with parametric-nam's own loader and compares
its output with `pnam-render`.

Memory: each thread holds working buffers for every width; a run with 10 threads, batch 64 and
`--crop-len 48000` peaked at about 2.4 GB.

## How it is checked

`tests/fixtures` holds values computed by PyTorch from param_train.py; `tools/make_reference.py` regenerates them
(developer tool, needs Python, PyTorch and a parametric-nam checkout). Test groups: model output, loss and gradients
(against float64 PyTorch), initial weights, other widths, the knob encoder and spectral norm (init, output,
gradients, exported fields), the end-of-run reports, random streams and train/val split, clipping + AdamW,
learning-rate schedules, the crops drawn in whole param_train runs, the exported fields, `metrics.csv` of whole runs
(with and without the optional features, including the guard's messages), resume (bit-identical), option refusal,
end to end.

With the same seed and options, this trainer starts from the same weights and draws the same crops and validation
windows as `param_train.py --device cpu`. In one 15-step run on a real dataset (batch 64, crop 48000) the
`metrics.csv` losses and ESRs agreed with param_train to within about 0.1 %. Training is chaotic, so loss curves track closely at first and drift apart
over many steps; equal final quality can only be judged from full runs.

## Soft bounds (export schema 4)

`--gamma-bound G`, `--beta-bound B` and `--act-bound S` bound the FiLM scale and shift and the pre-activation, with
the formulas of param_train.py: `gamma = 1 + G*tanh((raw-1)/G)` (G < 0 is its positive-only sigmoid form),
`beta = B*tanh(raw/B)`, and `h = S*tanh(h/S)` after FiLM, before the LeakyReLU. 0 turns each off. Any bound makes the
export schema 4 (`type` gets `+bound`; `film_bound` and `activation_bound` are written as param_train does), and a
checkpoint records them: `--resume` with different bounds is refused, `--init-from` allows them.

The bounds are checked against PyTorch (output, loss and gradients, both kernel layouts) and the files against the
NeuralAmpModelerCore schema 4 reader. The activation bound runs the scalar tanh path and costs about 7% per step at
width 4; the FiLM bounds cost nothing measurable. `--static` refuses all three: a standard NAM
file cannot carry them.

## Not implemented

Passing any of these options is an error:

- `--lora-rank`
- `--output-limit` (and `--overshoot-weight`, which only acts on the limiter's pre-limit output)
- `--device` other than `cpu`/`auto`; `--amp` other than `off`
- widths above 32

Also missing (no option involved):

- the GPU hang watchdog;
- knob-less datasets in the parametric layout (use `--static`); `outputs.npy` types other than float32; WAV encodings other than PCM 16/24/32 and float.

## Differences from param_train.py

- Checkpoints are this program's own format. It cannot read `.pt` files, and PyTorch cannot read `.ckpt` files.
- Resume continues exactly: the random-generator and schedule state are saved. param_train reseeds on resume.
- A fixed-`--epochs` run can only be resumed with the same `--epochs`, and a resume cannot switch between
  fixed and open-ended.
- `--resume` of a spectral-norm run needs `--spectral-norm`, and the reverse is refused too.
- `--device auto` means CPU here (param_train refuses to fall back to the CPU).
- The duplicate-output warning checks up to 20 evenly spaced rows, not a random 20.
- Exported JSON has the same fields and values, but numbers may be formatted differently.
- Console messages are shorter.

## Licence

MIT, see LICENSE. Third-party code: see THIRD_PARTY_NOTICES.md.

Thanks to Mike Oliphant's [cpugrad](https://github.com/mikeoliphant/cpugrad) (MIT), whose approach to CPU training of NAM models inspired this trainer and whose bundled PFFFT copy is used here.
