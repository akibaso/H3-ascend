# H3-ascend Verified Hardware Benchmarks

All measurements below were captured on a **single Huawei Atlas 300I Duo** PCIe card (**2× Ascend 310P3 dies**, 48 GB LPDDR4X per die / 96 GB total, ~43 GiB usable HBM per die, 2-Die Sequence Parallelism SP-2, INT8 W8A8 FRACTAL_NZ DiT + online FP16 Turbo v1.1 LoRA sidecar).

## 1. Attention Kernel & 50-Layer DiT SP-2 Step Benchmarks

### Attention Microbenchmark (`test_h3_flash_attn2`, 1 Die, `H=56, Sq=8285, Skv=16570, Dh=128`)

| Kernel | Latency / Layer | Throughput / Die | 50L Attn Total | vs `PFA_V3` | Accuracy (5/5 FP32-Ref Gates) |
|---|---:|---:|---:|---:|---|
| CANN `PromptFlashAttentionV3` (`H3_USE_PFA_V3=1`) | `580.00 ms` | `6.78 TFLOPS` | `29.00 s` | `1.00×` | `Skv <= 65,536` cap (`errno 561103` above) |
| **`K7 H3FlashAttn2` v10 (default, `fa_ws=nullptr`)** | **`331.71 ms`** | **`11.87 TFLOPS`** | **`16.59 s`** | **`1.75×`** | **`cos = 0.9999988–0.9999997`, `nan=0`** |
| `K8 H3SageAttn` v2 (`H3_SAGE_ATTN=1`, opt-in) | `845.70 ms` | `4.65 eff-TFLOPS` | `42.28 s` | `0.69×` | `cos = 0.9996598–0.9999926`, `nan=0` (480p vs FA2 `cos=0.999989`) |
| **Native 1080p `Skv=89,198` (`H=4, Sq=256`, `K7`)** | **`8.03 ms`** | **`5.82 TFLOPS`** | — | **Unlocked** | **`err = 0.00001`, `nan=0`** (`PFA_V3` crashes `errno 561103`) |

### Full 50-Layer DiT 2-Die SP-2 Step Timing (`test_m1_dit --sp2`)

| Mode | `480×832 5s` (`S=16,660`) | vs `PFA_V3` | `576×1024 5s` (`S=24,286`) | vs `PFA_V3` | 50L Golden (W8A8 vs BF16 Ref) / Parity |
|---|---:|---:|---:|---:|---|
| Baseline `PFA_V3` (`H3_USE_PFA_V3=1`) | `39.46 s/step` | `1.00×` | `76.21 s/step` | `1.00×` | `blk49=0.9469 \| v=0.9811 \| a=0.8834` |
| **Tier 1 Lossless `K7 H3FlashAttn2` (default)** | **`26.92 s/step`** | **`1.47×`** | **`50.01 s/step`** | **`1.52×`** | **`blk49=0.9560 \| v=0.9860 \| a=0.9115`; 1-Die vs SP-2 `cos=1.0000000`** |
| **Tier 2 `H3_SPARSE_ATTN=1` (`K7`, 62.5% tiles)** | **`21.33 s/step`** | **`1.85×`** | **`37.44 s/step`** | **`2.04×`** | `finite=1` |
| Opt-in `H3_SAGE_ATTN=1` (`K8`) | `51.68 s/step` | `0.76×` | — | — | `blk49=0.9225 \| v=0.9709 \| a=0.8608` (`PIPE_V`-bound on 310P3) |

### TE / VAE Phase 1 & Phase 3 Optimizations (`test_m2_te_vae`)

- **Phase 1 Cold Start** (on-chip `Qwen3-VL` + `Video VAE Encoder`): **`7.86×`** speedup vs v0.1 baseline.
- **Phase 3 2-Die Streaming Video VAE Decode**: **`1.89×` / `1.85×`** speedup (`PSNR = inf dB`, bit-exact vs single-die).

## 2. End-to-End Ref2VA Pipeline (`h3_ref2va_cli --phase all`)

| Preset | Resolution | Frames @ 24fps | Packed Seq `S` | Ref Images | Phase 1 Cold Compute / Cached | Phase 2 (8-step SP-2 DiT + LoRA) | Per-Step DiT | Phase 3 (Video + Audio VAE + Mux) | Total E2E (Warm Cache) | Peak Die 0 / Die 1 HBM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5.2s Portrait (v0.1 `PFA_V3` baseline)** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`7.41 min`) | `54.2s` | `89.4s` (`1.49 min`) | `534.8s` (`8.91 min`) | `25.1` / `24.6 GiB` |
| **5.2s Portrait — Tier 1 Lossless (`K7` + 2-Die VAE)** | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` (`vvae 4.67s`, `qwen 14.63s`) / `1.19s` | `336.34s` (`5.61 min`) | `41.15s` | `62.64s` (`vdec 44.03s`) | **`~400s` (`6.67 min`)** | `~25.5` / `24.8 GiB` |
| **5.2s Portrait — Tier 2 `H3_SPARSE_ATTN=1`** (`84.5%` tiles) | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.01s` | `301.44s` (`5.02 min`) | `36.88s` | `48.19s` (`vdec 44.20s`) | **`~351s` (`5.84 min`)** | `~25.5` / `24.8 GiB` |
| **5.2s Portrait — Tier 2 `Sparse + Taylor1`** (`SSIM=0.9155` vs Sparse) | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.19s` | **`257.78s` (`4.30 min`)** | `36.9s` full / Taylor skip | **`47.73s`** (`vdec 43.94s`) | **`~307s` (`5.11 min`)** | `~25.5` / `24.8 GiB` |
| **15.1s Portrait (v0.1 `PFA_V3` baseline)** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`38.52 min`) | `286.4s` | `257.2s` (`4.29 min`) | `2,583.2s` (`43.05 min`) | `29.1` / `27.0 GiB` |
| **5.2s Native 1080p (`K7` + `Sparse` + `Taylor1`, `S > 65,536`!)** | **`1088×1920`** | `124f` (`5.17s`) | **`89,198`** | `6` HD | `86.30s` (`vvae 12.41s`, `qwen 25.42s`) / `~1.8s` | **`2,528.58s` (`42.14 min`)** | `389s` full / **`89.5s` Taylor (`4.35×`)** | **`238.24s`** (`vdec 212.01s`, `adec 10.57s`) | **`~46.2 min`** (`49.38 min` cold) | **`32.74` / `30.96 GiB`** |

### Native 1080p (`1088×1920`, `S = 89,198`) vs Pre-Unlock `896×1600` (`PFA_V3`, `S = 65,518`)

| Metric | Pre-Unlock `896×1600` (`PFA_V3`, `S=65,518`) | Pre-Unlock `1088×1920` (`PFA_V3`, `S=89,198`) | **Native 1080p `1088×1920` (`K7` + `Sparse` + `Taylor1`, `S=89,198`)** |
|---|---:|---:|---:|
| Status | `99.97%` of `65,536` cap | **Crash `errno 561103`** (`Skv > 65,536`) | **PASS (`0` NaN/Inf, `0` outliers `>6`)** |
| Phase 1 (6 HD refs, `L=7,240`) | `~316s` cold / `1.78s` warm | Blocked | **`86.30s` cold** / `~1.8s` warm |
| Phase 2 DiT Denoise (`SP-2`) | `4,007.62s` (`497.7s/st × 8`) | Blocked | **`2,528.58s` (`42.14 min`)** (`63.6%` sparse tiles + `4.35×` Taylor steps) |
| Phase 2 Peak HBM (Die 0 / Die 1) | `31.17` / `29.05 GiB` | `34.09` / `31.99 GiB` | **`32.74` / `30.96 GiB`** (`10.5+ GiB` headroom) |
| Phase 3 (Video + Audio VAE + Mux) | `266.55s` (`vdec 257.66s`) | Blocked | **`238.24s`** (`vdec 212.01s`, `adec 10.57s`, `mux 2.96s`) |
| **Total E2E** | `4,288.77s` (`71.48 min` warm) | Blocked | **`~46.2 min` warm (`49.38 min` cold)** — **`1.46×` more pixels in `35%` less time** |

### Sub-Phase Breakdown (v0.1 `15.08s` Native Single-Take, `480×832`, 6 Refs, `S = 48,930`)

- **Phase 1 (Die 0 Qwen3-VL-32B || Die 1 Video VAE Encode)**:
  - Qwen3-VL-32B (`L_raw=1300` -> `seq_len=3644`, 6 vision inputs): `56.49s` total (`9.34s` load + `44.65s` prefill).
  - Video VAE Encode (6 reference frames): `134.17s` total (runs concurrently with Qwen3-VL on Die 1).
  - `.h3cond` SHA-256 disk cache hit on subsequent seeds: **`1.15s`**.
- **Phase 2 (2-Die SP-2 DiT + Online FP16 Turbo v1.1 LoRA)**:
  - Weight load + LoRA (`969.4 MiB/die`): `10.71s`.
  - Token Refiner (`L=3644`, cached across all 8 steps): `4.84s`.
  - 8 Euler steps (`shift_v=12.0, shift_a=3.0, CFG=1`): `286.0s – 286.6s/step` (`2,296.97s` denoise), 100% AICore utilization on both dies, 0 NaN/Inf, latent range `[-4.144, +4.313]`, `0` outlier tokens `>|8|`.
- **Phase 3 (Die 0 Causal Video VAE Decode || Die 1 Audio VAE Decode + FFmpeg Mux)**:
  - Die 1 Audio VAE Decode (FP32, `32 kHz` stereo, `482,400` samples): `25.76s` (`26.82s` w/ load), completely overlapped behind Video VAE.
  - Die 0 Video VAE Decode (causal sliding window `clip_length=17, token_drop=3`, flat HBM): `239.14s` (`249.13s` w/ load).
  - FFmpeg H.264 + AAC MP4 mux: `4.32s`.

## Reproducing

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
python3 benchmarks/bench_e2e.py \
  --cli ./build/h3_ref2va_cli \
  --inputs-dir ./work_demo \
  --out-dir ./bench_out \
  --presets 480x832x124,480x832x362
```
