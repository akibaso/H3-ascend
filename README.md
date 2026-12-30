# H3-Ascend

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Ascend%20310P3%20%2F%20CANN%209.x-green.svg)](docs/architecture.md)
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)

English | [简体中文](README_zh.md)

## Overview

H3-Ascend is a pure C++17 and Ascend C inference engine for MiniMax-H3 joint audio-video generation (`Ref2VA` and `T2VA`). It is built for a single Huawei Atlas 300I Duo card with two Ascend 310P3 dies (`dav-m200`) and has zero `torch_npu` dependency at inference time.

The repository contains the native C++17 runtime and model implementations, custom Ascend C kernels (`K1`–`K6`), weight-packing and input-preparation scripts, native unit tests, and benchmark utilities. It does **not** distribute model weights, LoRA adapters, tokenizer files, generated binaries, `.h3cond` caches, or media assets.

## Key highlights

- **End-to-end 3-phase pipeline** on a single Atlas 300I Duo card (`Qwen3-VL` + `Video VAE Encoder` → 50-layer `DiT` → `Video VAE Decoder` + `Audio VAE Decoder` + `ffmpeg` mux).
- **2-Die Sequence Parallelism (`SP-2`)** over PCIe P2P SDMA (`33.3 GB/s` bidirectional), scaling to native `15.1s` (`362` frames @ `24 fps`, `480×832`, `S = 48,930`) within `29.1 / 27.0 GiB` HBM per die.
- **INT8 ConvRot (`aclnnQuantMatmulV4`, `FRACTAL_NZ`) + Online FP16 Turbo LoRA (`.h3lora`)** with Regular Hadamard (`H4^4`) rotation and 6 custom Ascend C kernels (`h3_kernels`).
- **Power-of-two FP16 PFA scaling** (`kResidualScale=256`, `kQKPreScale=0.25`, `kVScale=32`) eliminating FP16 attention saturation across all 50 DiT layers (`0` NaN/Inf, `0` outlier tokens).
- **Causal sliding-window Video VAE decoding** (`clip_length=17`, `token_drop=3`) with spatial tile feathering and synchronized **32 kHz stereo Audio VAE** decoding.
- **SHA-256 `.h3cond` conditioning cache** so multi-seed generation skips Phase 1 encoding (`~1.0–1.15s` cache hit).

## Architecture

See [docs/architecture.md](docs/architecture.md) for hardware constraints on `dav-m200`, the 3-phase process-isolated pipeline, custom Ascend C kernels (`K1`–`K6`), online `.h3lora` math, and binary asset formats (`.h3bin`, `.h3lora`, `.h3cond`).

## Verified hardware benchmarks

All numbers below were measured on a **single Huawei Atlas 300I Duo** (`2× Ascend 310P3`, `48 GB × 2` LPDDR4X, `~43 GiB` usable HBM/die, 8-step Turbo `CFG=1`, online FP16 LoRA):

| Preset | Resolution | Frames @ 24fps | Packed `S` | Ref Images | Phase 1 (Cold / Cached) | Phase 2 (8-Step SP-2 DiT) | Phase 3 (VAE Dec + Mux) | Total E2E (Cached) | Peak HBM (Die 0 / Die 1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5.2s Portrait** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`54.2s/step`) | `89.4s` | **`534.8s`** (`8.9 min`) | `25.1` / `24.6 GiB` |
| **15.1s Portrait** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`286.4s/step`) | `257.2s` | **`2,583.2s`** (`43.1 min`) | `29.1` / `27.0 GiB` |

Full breakdown and reproduction command are in [benchmarks/BENCHMARK_RESULTS.md](benchmarks/BENCHMARK_RESULTS.md).

## Requirements and build

- Huawei Atlas 300I Duo (Ascend 310P3 / `dav-m200`) with CANN 9.x (`bisheng`, `aclnn`, `aclrt`).
- CMake 3.16+, GCC/G++ with C++17 and OpenMP, `ffmpeg`, and `ffprobe`.
- Python 3.10+ (`numpy`, `Pillow`, `safetensors`, `tokenizers`) for offline weight packing and input tokenization only.

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
bash scripts/build.sh
```

This builds `libh3_kernels.so`, `libh3_runtime.so`, `libh3_dit.so`, `libh3_m2.so`, the main CLI `./build/h3_ref2va_cli`, and the native verification tests (`test_m0_kernels`, `test_m1_dit`, `test_m2_te_vae`).

## Weight packing

Supply your own officially obtained MiniMax-H3 safetensors checkpoints and tokenizer file, then pack them into `.h3bin` and `.h3lora` binaries:

```bash
export H3_HF_MODEL_DIR=/path/to/minimax-h3-checkpoints
export H3_WEIGHTS_DIR=./weights
bash scripts/pack_weights.sh
```

Expected packed outputs under `${H3_WEIGHTS_DIR}` (not distributed with this repository):
- `h3_ref2va_turbo8_nz.h3bin` (INT8 ConvRot DiT weights)
- `h3_turbo_v1_1_lora_fp16.h3lora` (online FP16 Turbo LoRA sidecar)
- `h3_qwen3vl_nz.h3bin` (Qwen3-VL multimodal encoder)
- `h3_video_vae_nz.h3bin` (causal Video VAE encoder + decoder)
- `h3_audio_vae_fp32.h3bin` (32 kHz stereo Audio VAE decoder)

## Running Ref2VA / T2VA inference

Step 1 — Prepare deterministic token IDs and reference image tensors on CPU:

```bash
python3 scripts/prepare_ref2va_inputs.py \
  --prompt "A sunlit studio desk with warm cinematic lighting and soft ambient room tone." \
  --refs ./ref1.png ./ref2.png \
  --width 480 --height 832 \
  --tokenizer "${H3_TOKENIZER:-/path/to/tokenizer.json}" \
  --out-dir ./work_demo
```

Step 2 — Run end-to-end 3-phase generation on Atlas 300I Duo:

```bash
export H3_WEIGHTS_DIR=./weights
export H3_CACHE_DIR=./cache
export H3_WORK_DIR=./work_demo

./build/h3_ref2va_cli \
  --phase all \
  --inputs-dir ./work_demo \
  --width 480 --height 832 --frames 124 \
  --steps 8 --shift-v 12.0 --shift-a 3.0 --seed 42 \
  --out-mp4 ./outputs/demo_480x832.mp4
```

### Environment variables

Explicit CLI options always take precedence over environment defaults:

- `H3_HF_MODEL_DIR`: Source MiniMax-H3 checkpoint directory used by `scripts/pack_weights.sh` and as tokenizer fallback.
- `H3_WEIGHTS_DIR`: Base directory for packed `.h3bin` / `.h3lora` files (default: `./weights`).
- `H3_DIT_WEIGHTS`, `H3_LORA_WEIGHTS`, `H3_QWEN_WEIGHTS`, `H3_VIDEO_VAE_WEIGHTS`, `H3_AUDIO_VAE_WEIGHTS`: Per-model overrides.
- `H3_CACHE_DIR`, `H3_WORK_DIR`: Directories for `.h3cond` caches and temporary phase artifacts.
- `H3_TOKENIZER`: Default `tokenizer.json` path for `scripts/prepare_ref2va_inputs.py`.

## Verification and contribution

Run the 8-gate sanitization check before committing:

```bash
bash scripts/check_sanitization.sh
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for coding standards, Ascend 310P3 kernel constraints, and review requirements.

## Disclaimer

This repository contains inference engine source code, kernels, and tooling only. It does **not** distribute model weights, LoRA adapters, tokenizer files, or third-party media assets. Users must obtain model checkpoints independently and comply with their respective licenses.
