# H3-Ascend

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Ascend%20310P3%20%2F%20CANN%209.x-green.svg)](docs/architecture.md)
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)

[English](README.md) | 简体中文

## 概述

H3-Ascend 是一个纯 C++17 与 Ascend C 编写的 MiniMax-H3 音视频联合生成（`Ref2VA` / `T2VA`）推理引擎，面向单卡华为 Atlas 300I Duo（双 Ascend 310P3，`dav-m200`）设计，推理阶段零 `torch_npu` 依赖。

本仓库包含原生 C++17 运行时与模型实现、自定义 Ascend C 核函数（`K1`–`K8`）、权重打包与输入预处理脚本、原生单元/安全回归测试与基准工具。仓库**不分发**模型权重、LoRA 适配器、分词器文件、编译产物、`.h3cond` 缓存或任何媒体素材。

## 核心特性

- **单卡三阶段端到端流水线**：在单张 Atlas 300I Duo 上完成 `Qwen3-VL` + `Video VAE Encoder` → 50 层 `DiT` → `Video VAE Decoder` + `Audio VAE Decoder` + `ffmpeg` 封装；Phase 1 冷启动提速 `7.86×`，Phase 3 双 Die 流式解码提速 `1.89×`（`PSNR = inf dB`，逐比特等价）。
- **自定义 Ascend C `K7 H3FlashAttn2`（默认注意力后端）**：采用 Lazy L0C `O` 累积、硬件 `L0C f32→f16` 与零 `vexp` 纯 ALU IEEE-754 FP16 `2^y`，在 `480×832` SP-2 下达到 **`331.71 ms/层`（`11.87 TFLOPS/die`）**——比 CANN `PromptFlashAttentionV3`（`580 ms/层`）快 **`1.75×`**，整步 50L DiT 无损提速 **`1.47×`–`1.52×`**。
- **原生 1080p（`1088×1920`，`S = 89,198 > 65,536`）解锁**：`K7 H3FlashAttn2` 突破 CANN `PromptFlashAttentionV3` 的 `65,536` 序列上限（`errno 561103`），实测 `Skv = 89,198` 仅 `8.03 ms`（`5.82 TFLOPS/die`，`0` NaN/Inf）。
- **双 Die 序列并行（`SP-2`）**：基于 PCIe P2P SDMA（`33.3 GB/s` 双向）切分长序列，配合 `OpCache(2048)`、`DieWorkerPool` 与 50L AdaLN `mod_table` 预计算，单双 Die 数值完全一致（`cos = 1.0000000`）。
- **INT8 ConvRot（`aclnnQuantMatmulV4`, `FRACTAL_NZ`）+ 在线 FP16 Turbo LoRA（`.h3lora`）**：结合 Regular Hadamard（`H4^4`）激活旋转与 8 个定制 Ascend C 核函数（`K1`–`K8`，含可选 `K8 H3SageAttn`）。
- **可选 Tier 2 DiT 加速模式**：3D 时空块稀疏注意力（`H3_SPARSE_ATTN=1`，整步 DiT 提速 **`1.85×`–`2.04×`**）与 TaylorSeer 步间缓存（`H3_TAYLOR_MODE=1|2|3`）。
- **因果滑窗 Video VAE 解码**（`clip_length=17`, `token_drop=3`）+ 空间羽化拼缝 + 双 Die 流式解码，并行输出 **32 kHz 立体声 Audio VAE** 音轨。
- **SHA-256 `.h3cond` 条件缓存**：多 Seed 采样直接跳过 Phase 1 编码（热缓存命中约 `1.0–1.15s`）。

## 架构

硬件约束（`dav-m200`）、三阶段进程隔离流水线、自定义 Ascend C 核函数（`K1`–`K8`）、在线 `.h3lora` 机制及二进制格式规范（`.h3bin`、`.h3lora`、`.h3cond`）详见 [docs/architecture.md](docs/architecture.md)。

## 已验证硬件基准

以下数据均在**单张华为 Atlas 300I Duo**（`2× Ascend 310P3`，`48 GB × 2` LPDDR4X，每 Die 约 `43 GiB` 可用显存，8 步 Turbo `CFG=1`，在线 FP16 LoRA）上实测获得：

### 50 层 DiT SP-2 单步加速对比（`test_m1_dit --sp2`）

| 后端 / 模式 | `480×832 5s`（`S=16,660`） | 对比 `PFA_V3` | `576×1024 5s`（`S=24,286`） | 对比 `PFA_V3` | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| CANN `PFA_V3`（`H3_USE_PFA_V3=1`） | `39.46 s/step`（`580.0 ms/L` attn） | `1.00×` | `76.21 s/step` | `1.00×` | 序列硬上限 `Skv <= 65,536` |
| **Tier 1 无损 `K7 H3FlashAttn2`（默认）** | **`26.92 s/step`**（`331.7 ms/L` attn） | **`1.47×` DiT / `1.75×` attn** | **`50.01 s/step`** | **`1.52×` DiT** | 纯无损；解锁原生 1080p `Skv=89,198` |
| **Tier 2 `H3_SPARSE_ATTN=1`（`K7`）** | **`21.33 s/step`** | **`1.85×` DiT** | **`37.44 s/step`** | **`2.04×` DiT** | 可选 3D 时空块稀疏 |
| 可选 `H3_SAGE_ATTN=1`（`K8`） | `51.68 s/step`（`845.7 ms/L` attn） | `0.76×` | — | — | 可选 INT8 `Q@K^T`；310P3 受 `PIPE_V` 限制慢于 K7 |

### 端到端 Ref2VA 预设（`h3_ref2va_cli --phase all`）

| 预设 | 分辨率 | 帧数 @ 24fps | 打包序列 `S` | 参考图数 | Phase 1（冷计算 / 热缓存） | Phase 2（8 步 SP-2 DiT） | Phase 3（VAE 解码 + 封装） | 端到端总耗时（热缓存） | 峰值显存（Die 0 / Die 1） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5.2s 竖屏（v0.1 `PFA_V3` 基线）** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`54.2s/step`) | `89.4s` | `534.8s`（`8.91 min`） | `25.1` / `24.6 GiB` |
| **5.2s 竖屏 — Tier 1 无损（`K7` + 双 Die VAE）** | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.19s` | `336.3s` (`41.2s/step`) | `62.6s`（`vdec 44.0s`） | **`~400s`**（`6.67 min`） | `~25.5` / `24.8 GiB` |
| **5.2s 竖屏 — Tier 2 `Sparse`**（`H3_SPARSE_ATTN=1`） | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.01s` | `301.4s` (`36.9s/step`) | `48.2s`（`vdec 44.2s`） | **`~351s`**（`5.84 min`） | `~25.5` / `24.8 GiB` |
| **5.2s 竖屏 — Tier 2 `Sparse + Taylor1`**（`SSIM=0.9155`） | `480×832` | `124f` (`5.17s`) | `20,720` | `6` | `19.3s` / `1.19s` | **`257.8s`** | **`47.7s`**（`vdec 43.9s`） | **`~307s`**（`5.11 min`） | `~25.5` / `24.8 GiB` |
| **15.1s 竖屏（v0.1 `PFA_V3` 基线）** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`286.4s/step`) | `257.2s` | `2,583.2s`（`43.05 min`） | `29.1` / `27.0 GiB` |
| **5.2s 原生 1080p（`K7` + `Sparse` + `Taylor1`，`S > 65,536`!）** | **`1088×1920`** | `124f` (`5.17s`) | **`89,198`** | `6` HD | `86.3s` / `~1.8s` | **`2,528.6s`**（全步 `389s` / Taylor `89.5s`） | **`238.2s`**（`vdec 212.0s`） | **`~46.2 min`**（冷启动 `49.38 min`） | **`32.7` / `31.0 GiB`** |

详细分阶段拆解（含 Tier 1 / Tier 2 / 原生 1080p 与旧 `896×1600` 对比）与复现命令见 [benchmarks/BENCHMARK_RESULTS.md](benchmarks/BENCHMARK_RESULTS.md)。

## 环境与构建

- 华为 Atlas 300I Duo（Ascend 310P3 / `dav-m200`）与 CANN 9.x（`bisheng`、`aclnn`、`aclrt`）。
- CMake 3.16+、支持 C++17 与 OpenMP 的 GCC/G++、`ffmpeg` 与 `ffprobe`。
- Python 3.10+（`numpy`、`Pillow`、`safetensors`、`tokenizers`），仅用于离线权重打包与输入分词预处理。

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
bash scripts/build.sh
```

构建产物包括 `libh3_kernels.so`、`libh3_runtime.so`、`libh3_dit.so`、`libh3_m2.so`、主命令行程序 `./build/h3_ref2va_cli` 以及原生测试程序（`test_m0_kernels`、`test_h3_flash_attn2`、`test_m1_dit`、`test_m2_te_vae`、`test_p0_fixes`）。

## 权重打包

请自行合法获取 MiniMax-H3 官方 safetensors 权重与分词器文件，随后执行打包脚本生成 `.h3bin` 与 `.h3lora`：

```bash
export H3_HF_MODEL_DIR=/path/to/minimax-h3-checkpoints
export H3_WEIGHTS_DIR=./weights
bash scripts/pack_weights.sh
```

打包完成后在 `${H3_WEIGHTS_DIR}` 下应包含以下文件（不随本仓库分发）：
- `h3_ref2va_turbo8_nz.h3bin`（INT8 ConvRot DiT 权重）
- `h3_turbo_v1_1_lora_fp16.h3lora`（在线 FP16 Turbo LoRA 侧挂权重）
- `h3_qwen3vl_nz.h3bin`（Qwen3-VL 多模态编码器）
- `h3_video_vae_nz.h3bin`（因果 Video VAE 编码器与解码器）
- `h3_audio_vae_fp32.h3bin`（32 kHz 立体声 Audio VAE 解码器）

## 运行 Ref2VA / T2VA 推理

步骤 1 — 在 CPU 上生成确定性 Token ID 与参考图张量：

```bash
python3 scripts/prepare_ref2va_inputs.py \
  --prompt "A sunlit studio desk with warm cinematic lighting and soft ambient room tone." \
  --refs ./ref1.png ./ref2.png \
  --width 480 --height 832 \
  --tokenizer "${H3_TOKENIZER:-/path/to/tokenizer.json}" \
  --out-dir ./work_demo
```

步骤 2 — 在 Atlas 300I Duo 上执行三阶段端到端生成：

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

### 环境变量

显式命令行参数始终优先于环境变量默认值：

- `H3_HF_MODEL_DIR`：`scripts/pack_weights.sh` 的原始 MiniMax-H3 权重目录（同时作为分词器回退目录）。
- `H3_WEIGHTS_DIR`：打包后的 `.h3bin` / `.h3lora` 默认目录（默认 `./weights`）。
- `H3_DIT_WEIGHTS`、`H3_LORA_WEIGHTS`、`H3_QWEN_WEIGHTS`、`H3_VIDEO_VAE_WEIGHTS`、`H3_AUDIO_VAE_WEIGHTS`：各模型权重路径覆盖。
- `H3_CACHE_DIR`、`H3_WORK_DIR`：`.h3cond` 条件缓存与中间工作目录。
- `H3_TOKENIZER`：`scripts/prepare_ref2va_inputs.py` 默认 `tokenizer.json` 路径。
- `H3_USE_PFA_V3`：设为 `1` 时从默认 `K7 H3FlashAttn2` 回退到 CANN `PromptFlashAttentionV3`（`Skv <= 65,536`）。
- `H3_SPARSE_ATTN`：设为 `1` 开启可选 3D 时空块稀疏注意力（支持 `H3_SPARSE_WINDOW_T` / `H3_SPARSE_STRIDE_T` / `H3_SPARSE_DENSE_HEAD` / `H3_SPARSE_DENSE_TAIL`）。
- `H3_TAYLOR_MODE`：设为 `1` / `2`（主干增量外推）或 `3`（速度空间外推）开启可选 TaylorSeer 步间缓存（自动启用 `H3DiTEngine::sample_euler`）。
- `H3_SAGE_ATTN`、`H3_SAGE_SMOOTH_K`：设 `H3_SAGE_ATTN=1` 开启可选 `K8 H3SageAttn` INT8 `Q@K^T` 注意力（注：310P3 注意力受 `PIPE_V` 瓶颈限制，实测慢于默认 `K7 H3FlashAttn2`）。
- `H3_FORCE_1D_ALLGATHER`：设为 `1` 强制使用非 P2P 串行 K/V 汇聚回退路径。
- `H3_VERIFY_WEIGHTS_CRC`：设为 `1` 时在每次加载校验全部多 GB `.h3bin` 张量载荷 CRC32（默认已始终校验文件头与索引 CRC32）。

## 验证与贡献

提交代码前请运行 8 门禁脱敏检查与 CPU 安全回归测试：

```bash
bash scripts/check_sanitization.sh
python3 -B tests/test_p0_fixes_security.py
```

开发流程、Ascend 310P3 核函数约束与评审清单详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 免责声明

本仓库仅包含推理引擎源码、核函数与辅助脚本，**不分发**任何模型权重、LoRA 适配器、分词器文件或第三方受版权保护的媒体素材。使用者需自行获取模型权重并遵守对应许可协议。
