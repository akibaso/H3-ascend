# H3-ascend Verified Hardware Benchmarks

All measurements below were captured on a **single Huawei Atlas 300I Duo** PCIe card (**2× Ascend 310P3 dies**, 48 GB LPDDR4X per die / 96 GB total, ~43 GiB usable HBM per die under CANN 8.5, 2-Die Sequence Parallelism SP-2, INT8 W8A8 FRACTAL_NZ DiT + online FP16 Turbo v1.1 LoRA sidecar).

## End-to-End Ref2VA Pipeline (`h3_ref2va_cli --phase all`)

| Preset | Resolution | Frames @ 24fps | Packed Seq `S` | Ref Images | Phase 1 Cold / Cached | Phase 2 (8-step SP-2 DiT + LoRA) | Per-Step DiT | Phase 3 (Video + Audio VAE + Mux) | Total E2E (Cached `.h3cond`) | Peak Die 0 / Die 1 HBM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5.2s Portrait** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`7.41 min`) | `54.2s` | `89.4s` (`1.49 min`) | **`534.8s` (`8.91 min`)** | `25.1 GiB` / `24.6 GiB` |
| **15.1s Portrait (Max Native)** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`38.52 min`) | `286.4s` | `257.2s` (`4.29 min`) | **`2,583.2s` (`43.05 min`)** | `29.1 GiB` / `27.0 GiB` |

### Sub-Phase Breakdown (`15.08s` Native Single-Take, `480×832`, 6 Refs, `S = 48,930`)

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
