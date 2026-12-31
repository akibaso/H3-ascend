# Architecture

## Hardware and platform constraints

H3-Ascend targets a single Huawei Atlas 300I Duo card equipped with two Ascend 310P3 dies (`dav-m200`), 8 AI Cores per die, `43.24 + 42.67 GiB` usable HBM, `204.8 GB/s` per-die HBM bandwidth, and `33.28 GB/s` bidirectional PCIe P2P SDMA between the two dies (no HCCS interconnect, no FixPipe unit, and zero `torch_npu` dependency).

All Ascend C kernels and C++ runtime paths observe the following hardware constraints:

- `blockDim <= 8` and unified buffer (`UB`) budget `<= 240 KiB` per AI Core.
- No native BF16 execution on `dav-m200`; compute paths run in INT8 (`aclnnQuantMatmulV4` with `NZ` weight layout), FP16 (`aclnnMm` / custom `K7 H3FlashAttn2` / fallback `aclnnPromptFlashAttentionV3`), and FP32 where precision requires it.
- Attention on `dav-m200` is **`PIPE_V` (Vector Softmax) bound** (`vexp` takes ~50 cycles/repeat while Cube `Q@K^T` + `P@V` is ~56 ms/layer at `480×832`). `K7 H3FlashAttn2` eliminates `vexp` using pure 128-wide ALU IEEE-754 FP16 `2^y` (`Muls<int16_t>(1024)` + degree-3 Horner), hardware `L0C f32→f16` (`CRMODE_F32toF16_NONE`), and Lazy L0C `O` accumulation (`cmatrixInitVal=false`), reaching **`331.71 ms/layer` (`11.87 TFLOPS/die`, `1.75×` faster than CANN `PFA_V3`)** and unlocking arbitrary sequence lengths `Skv > 65,536` (native 1080p `Skv = 89,198`).
- FP32 convolution and matrix ops use `cube_math = 1` (`ALLOW_FP32_DOWN_PRECISION`) because 310P3 has no native FP32 Cube unit.
- Masked attention in Qwen3-VL pads sequence lengths to multiples of 128 (`S_pad = ceil(S / 128) * 128`) when running on `PromptFlashAttentionV3`.

## End-to-end 3-phase pipeline

The CLI (`h3_ref2va_cli`) orchestrates three isolated subprocess phases (`--phase 1|2|3`) via `fork()` + `execv()` so CANN allocator pools are cleanly reclaimed between stages:

1. **Phase 1 — Conditioning & Reference Encoding (`Die 0 || Die 1`)**
   - **Die 0**: `Qwen3-VL` multimodal encoder (27-layer ViT + 50-layer LLM, extracting unnormalized layer-50 hidden states `[S_txt, 5120]` and exact token tags for `<Picture 1..N>`).
   - **Die 1**: `Video VAE Encoder` (encodes each `T=1` reference image into `[1, 24, 1, H/16, W/16]` latents).
   - Outputs are cached to a SHA-256 keyed `.h3cond` (`H3CND002`) binary file for instant reuse across seeds, resolutions, or durations.
2. **Phase 2 — 50-Layer Joint Audio-Video DiT (`2-Die SP-2`)**
   - Packs `[text_tokens, ref_img_tokens, video_tokens, audio_tokens]` into a unified sequence of length `S` (e.g., `S=19,572` for `5.2s @ 480×832`, `S=48,930` for `15.1s @ 480×832`).
   - Runs **Sequence Parallelism (`SP-2`)** across Die 0 and Die 1 via persistent `DieWorkerPool` + `OpCache(2048)` + precomputed 50-layer AdaLN `mod_table`: each die owns `S/2` tokens (`S` padded to an even count), computes Q/K/V, gathers full K/V across dies over P2P SDMA (`H3_FORCE_1D_ALLGATHER=1` fallback), runs local `Q_half @ K_full^T @ V_full` via default `K7 H3FlashAttn2` (with optional `H3_SPARSE_ATTN=1` block-sparse mask, opt-in `K8 H3SageAttn`, or `H3_USE_PFA_V3=1` fallback), and runs FFN locally.
   - Integrates Dual-Shift Euler flow matching (`shift_v = 12.0`, `shift_a = 3.0`, 8 Turbo steps, `CFG = 1`) with optional TaylorSeer step caching (`H3_TAYLOR_MODE=1|2|3`).
3. **Phase 3 — Joint Audio-Video Decoding & Muxing (`Die 0 || Die 1`, 2-Die Streaming Decode)**
   - **Die 0 + Die 1**: `Video VAE Decoder` using temporal sliding-window clip decoding (`clip_length = 17`, `token_drop = 3`, `17k + 5` frame alignment), spatial tile feathering, and 2-die streaming chunk parallelism (`1.89×` speedup, `PSNR = inf dB` bit-exact).
   - **Die 1**: `Audio VAE Decoder` producing 32 kHz stereo PCM (`audio_t = round(F / 24 * 40)`).
   - `ffmpeg` muxes H.264 video and 32 kHz stereo AAC audio (`-shortest`) into the final `.mp4`.

## DiT quantization, online Turbo LoRA, and FP16 PFA scaling

- **INT8 ConvRot (`QMM_V4` + `NZ-B`)**: DiT linear weights use per-channel INT8 quantization with blockwise Regular Hadamard (`H4^4`, size 256) rotation applied on the activation side by custom Ascend C kernels, achieving `70–75 TOPS/die` on `aclnnQuantMatmulV4`.
- **Online FP16 `.h3lora` sidecar (`969.37 MiB/die`)**: MiniMax-H3 Turbo v1.1 applies 126 active LoRA pairs (`scale = 0.0625`) across blocks `0..3, 10..36` and block `37` attention. Because naive offline INT8 re-quantization rounds small `scale = 0.0625` LoRA deltas to zero, the engine loads a pre-rotated FP16 `.h3lora` (`H3LORA01`) sidecar and evaluates `scale * (x_rot @ A_rot^T) @ B^T` online via `aclnnMm`.
- **Power-of-two FP16 PFA scaling**: Deep layers in the 50-layer DiT can reach large activation norms that saturate FP16 `Q@K^T` or `softmax(QK^T)V` inside `PromptFlashAttentionV3`. Three exact power-of-two scales keep the entire residual stream and attention pipeline inside safe FP16 dynamic range with zero mantissa rounding loss:
  - `kResidualScale = 256.0` (stores residual stream divided by 256)
  - `kQKPreScale = 0.25` (pre-scales Q and K before `PFA_V3` with compensating softmax scale)
  - `kVScale = 32.0` (scales V down before `PFA_V3` and restores after attention)

## Custom Ascend C kernels (`kernels/`)

Eight domain-specific Ascend C kernels (`h3_kernels`) eliminate CPU fallbacks, replace CANN attention limits, and fuse elementwise/rotation paths on `dav-m200`:

| Kernel | Function |
| :--- | :--- |
| `K1` | Fused `RMSNorm + AdaLN + Regular Hadamard (H4^4) + Dynamic Per-Token INT8 Quantization` |
| `K2` | `Gated Residual Add` and `SwiGLU` fused activation |
| `K3` | `3D Multimodal RoPE` (video `(t, h, w)`, reference image, text, and audio positional tables) |
| `K4` | `Hadamard Transform (H4^4) + Dynamic Per-Token INT8 Quantization` for FFN down-projection |
| `K5` | Fused `QK-RMSNorm + 3D RoPE + Power-of-Two QK/V Pre-Scaling` |
| `K6` | `Audio VAE` vectorized `SnakeBeta` / elementwise helper kernels |
| `K7` | `H3FlashAttn2` (default): `G=2, BQ=128, BK=128` FP16 FlashAttention-2 with Lazy L0C `O` accumulation, HW `L0C f32→f16`, zero-`vexp` pure-ALU `2^y`, block-sparse mask, and arbitrary `Skv > 65,536` (native 1080p) |
| `K8` | `H3SageAttn` (opt-in `H3_SAGE_ATTN=1`): Smooth-K + per-token INT8 `Q@K^T` Cube + FP16 `P@V` with Lazy L0C + pure-ALU `2^y` (verified `cos>=0.99966`; slower than `K7` on `PIPE_V`-bound 310P3) |

## Binary asset formats

All packed model files are self-contained little-endian binaries with 64-byte aligned tensor payloads and CRC32 integrity checks (header, index, and payload):

- **`.h3bin` (`H3BIN001`)**: Packed weights for DiT, Qwen3-VL, Video VAE, and Audio VAE.
- **`.h3lora` (`H3LORA01`)**: Online FP16 pre-rotated Turbo LoRA sidecar (`126` active `(A_rot, B)` pairs).
- **`.h3cond` (`H3CND002`)**: Cached Phase 1 conditioning bundle (`text_embeds`, `token_tags`, and `ref_img` Video VAE latents) keyed by SHA-256 of prompt tokens and reference inputs.

## Current scope

- Supported: `T2VA` (text-to-video-audio) and `Ref2VA` with up to 9 image references (`<Picture 1..N>`), 8-step Turbo (`CFG = 1`), dual-shift Euler sampling, arbitrary 32-aligned resolutions including native 1080p (`1088×1920`, `S = 89,198`), long-horizon generation (`15s+`), and opt-in `H3_SPARSE_ATTN` / `H3_TAYLOR_MODE` / `H3_SAGE_ATTN`.
- Deferred to future releases: first/last-frame keyframe conditioning (`FL2VA`), video/audio reference inputs (`AudioVae::encode`), and non-Turbo `CFG > 1` dual-branch sampling.
