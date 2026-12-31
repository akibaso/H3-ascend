# H3-Ascend

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Ascend%20310P3%20%2F%20CANN%209.x-green.svg)](docs/architecture.md)
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)

English | [简体中文](README_zh.md)

## Overview

H3-Ascend is a pure C++17 and Ascend C inference engine for MiniMax-H3 joint audio-video generation (`Ref2VA` and `T2VA`). It is built for a single Huawei Atlas 300I Duo card with two Ascend 310P3 dies (`dav-m200`) and has zero `torch_npu` dependency at inference time.

The repository contains the native C++17 runtime and model implementations, custom Ascend C kernels (`K1`–`K8`), weight-packing and input-preparation scripts, native unit/security tests, and benchmark utilities. It does **not** distribute model weights, LoRA adapters, tokenizer files, generated binaries, `.h3cond` caches, or media assets.

## Key highlights

- **End-to-end 3-phase pipeline** on a single Atlas 300I Duo card (`Qwen3-VL` + `Video VAE Encoder` → 50-layer `DiT` → `Video VAE Decoder` + `Audio VAE Decoder` + `ffmpeg` mux), with `7.86×` Phase 1 cold-start speedup and `1.89×` 2-die streaming Phase 3 decode (`PSNR = inf dB`, bit-exact).
- **Custom Ascend C `K7 H3FlashAttn2` (default attention backend)** with Lazy L0C `O` accumulation, hardware `L0C f32→f16`, and zero-`vexp` pure-ALU IEEE-754 FP16 `2^y`: **`331.71 ms/layer` (`11.87 TFLOPS/die`)** on `480×832` SP-2 — **`1.75×` faster than CANN `PromptFlashAttentionV3`** (`580 ms/layer`) and **`1.47×`–`1.52×` faster full 50L DiT steps** with zero accuracy loss.
- **Native 1080p (`1088×1920`, `S = 89,198 > 65,536`) unlocked**: `K7 H3FlashAttn2` removes CANN `PromptFlashAttentionV3`'s `65,536`-token ceiling (`errno 561103`), verified at `Skv = 89,198` (`8.03 ms`, `5.82 TFLOPS/die`, `0` NaN/Inf).
- **2-Die Sequence Parallelism (`SP-2`)** over PCIe P2P SDMA (`33.3 GB/s` bidirectional), with `OpCache(2048)` + `DieWorkerPool` + 50L AdaLN `mod_table` precomputation and bit-identical 1-die vs 2-die parity (`cos = 1.0000000`).
- **INT8 ConvRot (`aclnnQuantMatmulV4`, `FRACTAL_NZ`) + Online FP16 Turbo LoRA (`.h3lora`)** with Regular Hadamard (`H4^4`) rotation and 8 custom Ascend C kernels (`K1`–`K8`, including opt-in `K8 H3SageAttn`).
- **Opt-in Tier 2 DiT acceleration**: 3D spatiotemporal block-sparse attention (`H3_SPARSE_ATTN=1`, **`1.85×`–`2.04×`** full DiT speedup) and TaylorSeer step caching (`H3_TAYLOR_MODE=1|2|3`).
- **Causal sliding-window Video VAE decoding** (`clip_length=17`, `token_drop=3`) with spatial tile feathering, 2-die streaming decode, and synchronized **32 kHz stereo Audio VAE** decoding.
- **SHA-256 `.h3cond` conditioning cache** so multi-seed generation skips Phase 1 encoding (`~1.0–1.15s` cache hit).

## Architecture

See [docs/architecture.md](docs/architecture.md) for hardware constraints on `dav-m200`, the 3-phase process-isolated pipeline, custom Ascend C kernels (`K1`–`K8`), online `.h3lora` math, and binary asset formats (`.h3bin`, `.h3lora`, `.h3cond`).

## Verified hardware benchmarks

All numbers below were measured on a **single Huawei Atlas 300I Duo** (`2× Ascend 310P3`, `48 GB × 2` LPDDR4X, `~43 GiB` usable HBM/die, 8-step Turbo `CFG=1`, online FP16 LoRA):

### DiT 50-Layer SP-2 Step Speedups (`test_m1_dit --sp2`)

| Backend / Mode | `480×832 5s` (`S=16,660`) | vs `PFA_V3` | `576×1024 5s` (`S=24,286`) | vs `PFA_V3` | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| CANN `PFA_V3` (`H3_USE_PFA_V3=1`) | `39.46 s/step` (`580.0 ms/L` attn) | `1.00×` | `76.21 s/step` | `1.00×` | Hard cap `Skv <= 65,536` |
| **Tier 1 Lossless `K7 H3FlashAttn2` (default)** | **`26.92 s/step`** (`331.7 ms/L` attn) | **`1.47×` DiT / `1.75×` attn** | **`50.01 s/step`** | **`1.52×` DiT** | Lossless; unlocks native 1080p `Skv=89,198` |
| **Tier 2 `H3_SPARSE_ATTN=1` (`K7`)** | **`21.33 s/step`** | **`1.85×` DiT** | **`37.44 s/step`** | **`2.04×` DiT** | Opt-in 3D spatiotemporal block-sparse |
| Opt-in `H3_SAGE_ATTN=1` (`K8`) | `51.68 s/step` (`845.7 ms/L` attn) | `0.76×` | — | — | Opt-in INT8 `Q@K^T`; slower on 310P3 `PIPE_V` |

### End-to-End Ref2VA Presets (`h3_ref2va_cli --phase all`)

| Preset | Resolution | Frames @ 24fps | Packed `S` | Ref Images | Phase 1 (Cold Compute / Cached) | Phase 2 (8-Step SP-2 DiT) | Phase 3 (VAE Dec + Mux) | Total E2E (Warm Cache) | Peak HBM (Die 0 / Die 1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5.2s Portrait (v0.1 `PFA_V3` baseline)** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`54.2s/step`) | `89.4s` | `534.8s` (`8.91 min`) | `25.1` / `24.6 GiB` |
| **5.2s Portrait — Tier 1 Lossless (`K7` + 2-Die VAE)** | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.19s` | `336.3s` (`41.2s/step`) | `62.6s` (`vdec 44.0s`) | **`~400s`** (`6.67 min`) | `~25.5` / `24.8 GiB` |
| **5.2s Portrait — Tier 2 `Sparse`** (`H3_SPARSE_ATTN=1`) | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.01s` | `301.4s` (`36.9s/step`) | `48.2s` (`vdec 44.2s`) | **`~351s`** (`5.84 min`) | `~25.5` / `24.8 GiB` |
| **5.2s Portrait — Tier 2 `Sparse + Taylor1`** (`SSIM=0.9155`) | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.19s` | **`257.8s`** | **`47.7s`** (`vdec 43.9s`) | **`~307s`** (`5.11 min`) | `~25.5` / `24.8 GiB` |
| **15.1s Portrait (v0.1 `PFA_V3` baseline)** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`286.4s/step`) | `257.2s` | `2,583.2s` (`43.05 min`) | `29.1` / `27.0 GiB` |
| **5.2s Native 1080p (`K7` + `Sparse` + `Taylor1`, `S > 65,536`!)** | **`1088×1920`** | `124f` (`5.17s`) | **`89,198`** | `6` HD | `86.3s` / `~1.8s` | **`2,528.6s`** (`389s` full / `89.5s` Taylor) | **`238.2s`** (`vdec 212.0s`) | **`~46.2 min`** (`49.38 min` cold) | **`32.7` / `31.0 GiB`** |

Full breakdown (including Tier 1 / Tier 2 / Native 1080p E2E runs vs pre-unlock `896×1600`) and reproduction commands are in [benchmarks/BENCHMARK_RESULTS.md](benchmarks/BENCHMARK_RESULTS.md).

## Requirements and build

- Huawei Atlas 300I Duo (Ascend 310P3 / `dav-m200`) with CANN 9.x (`bisheng`, `aclnn`, `aclrt`).
- CMake 3.16+, GCC/G++ with C++17 and OpenMP, `ffmpeg`, and `ffprobe`.
- Python 3.10+ (`numpy`, `Pillow`, `safetensors`, `tokenizers`) for offline weight packing and input tokenization only.

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
bash scripts/build.sh
```

This builds `libh3_kernels.so`, `libh3_runtime.so`, `libh3_dit.so`, `libh3_m2.so`, the main CLI `./build/h3_ref2va_cli`, and the native verification tests (`test_m0_kernels`, `test_h3_flash_attn2`, `test_m1_dit`, `test_m2_te_vae`, `test_p0_fixes`).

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
- `H3_USE_PFA_V3`: Set to `1` to fall back from default `K7 H3FlashAttn2` to CANN `PromptFlashAttentionV3` (`Skv <= 65,536`).
- `H3_SPARSE_ATTN`: Set to `1` to enable opt-in 3D spatiotemporal block-sparse attention (tunable via `H3_SPARSE_WINDOW_T`, `H3_SPARSE_STRIDE_T`, `H3_SPARSE_DENSE_HEAD`, `H3_SPARSE_DENSE_TAIL`).
- `H3_TAYLOR_MODE`: Set to `1` / `2` (trunk-delta) or `3` (velocity-space) to enable opt-in TaylorSeer step caching (automatically routes CLI Phase 2 through `H3DiTEngine::sample_euler`).
- `H3_SAGE_ATTN`, `H3_SAGE_SMOOTH_K`: Set `H3_SAGE_ATTN=1` to enable opt-in `K8 H3SageAttn` INT8 `Q@K^T` attention (note: slower than default `K7 H3FlashAttn2` on 310P3 because attention is `PIPE_V`-bound).
- `H3_FORCE_1D_ALLGATHER`: Set to `1` to force the serial 1-die-safe K/V gather fallback instead of P2P SDMA.
- `H3_VERIFY_WEIGHTS_CRC`: Set to `1` to verify full multi-GB `.h3bin` tensor payload CRC32 on every load (header and index CRC32 are always verified by default).

## Verification and contribution

Run the 8-gate sanitization check and CPU security suite before committing:

```bash
bash scripts/check_sanitization.sh
python3 -B tests/test_p0_fixes_security.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for coding standards, Ascend 310P3 kernel constraints, and review requirements.

## Disclaimer

This repository contains inference engine source code, kernels, and tooling only. It does **not** distribute model weights, LoRA adapters, tokenizer files, or third-party media assets. Users must obtain model checkpoints independently and comply with their respective licenses.
