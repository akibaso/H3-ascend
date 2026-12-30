# H3-Ascend

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Ascend%20310P3%20%2F%20CANN%209.x-green.svg)](docs/architecture.md)
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)

[English](README.md) | 简体中文

## 概述

H3-Ascend 是一个纯 C++17 与 Ascend C 编写的 MiniMax-H3 音视频联合生成（`Ref2VA` / `T2VA`）推理引擎，面向单卡华为 Atlas 300I Duo（双 Ascend 310P3，`dav-m200`）设计，推理阶段零 `torch_npu` 依赖。

本仓库包含原生 C++17 运行时与模型实现、自定义 Ascend C 核函数（`K1`–`K6`）、权重打包与输入预处理脚本、原生回归测试与基准工具。仓库**不分发**模型权重、LoRA 适配器、分词器文件、编译产物、`.h3cond` 缓存或任何媒体素材。

## 核心特性

- **单卡三阶段端到端流水线**：在单张 Atlas 300I Duo 上完成 `Qwen3-VL` + `Video VAE Encoder` → 50 层 `DiT` → `Video VAE Decoder` + `Audio VAE Decoder` + `ffmpeg` 封装。
- **双 Die 序列并行（`SP-2`）**：基于 PCIe P2P SDMA（`33.3 GB/s` 双向）切分长序列，原生支持 `15.1s`（`362` 帧 @ `24 fps`，`480×832`，`S = 48,930`），双 Die 峰值显存仅 `29.1 / 27.0 GiB`。
- **INT8 ConvRot（`aclnnQuantMatmulV4`, `FRACTAL_NZ`）+ 在线 FP16 Turbo LoRA（`.h3lora`）**：结合 Regular Hadamard（`H4^4`）激活旋转与 6 个定制 Ascend C 核函数（`h3_kernels`）。
- **2 的幂 FP16 PFA 缩放机制**（`kResidualScale=256`, `kQKPreScale=0.25`, `kVScale=32`）：根除 50 层 DiT 深层注意力 FP16 溢出（`0` NaN/Inf、`0` 异常值 token）。
- **因果滑窗 Video VAE 解码**（`clip_length=17`, `token_drop=3`）+ 空间羽化拼缝，并行输出 **32 kHz 立体声 Audio VAE** 音轨。
- **SHA-256 `.h3cond` 条件缓存**：多 Seed 采样直接跳过 Phase 1 编码（热缓存命中约 `1.0–1.15s`）。

## 架构

硬件约束（`dav-m200`）、三阶段进程隔离流水线、自定义 Ascend C 核函数（`K1`–`K6`）、在线 `.h3lora` 机制及二进制格式规范（`.h3bin`、`.h3lora`、`.h3cond`）详见 [docs/architecture.md](docs/architecture.md)。

## 已验证硬件基准

以下数据均在**单张华为 Atlas 300I Duo**（`2× Ascend 310P3`，`48 GB × 2` LPDDR4X，每 Die 约 `43 GiB` 可用显存，8 步 Turbo `CFG=1`，在线 FP16 LoRA）上实测获得：

| 预设 | 分辨率 | 帧数 @ 24fps | 打包序列 `S` | 参考图数 | Phase 1（冷 / 热缓存） | Phase 2（8 步 SP-2 DiT） | Phase 3（VAE 解码 + 封装） | 端到端总耗时（热缓存） | 峰值显存（Die 0 / Die 1） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5.2s 竖屏** | `480×832` | `124f` (`5.17s`) | `19,572` | `4` | `113.4s` / `1.0s` | `444.4s` (`54.2s/step`) | `89.4s` | **`534.8s`**（`8.9 min`） | `25.1` / `24.6 GiB` |
| **15.1s 竖屏** | `480×832` | `362f` (`15.08s`) | `48,930` | `6` | `134.2s` / `1.15s` | `2,311.5s` (`286.4s/step`) | `257.2s` | **`2,583.2s`**（`43.1 min`） | `29.1` / `27.0 GiB` |

详细分阶段拆解与复现命令见 [benchmarks/BENCHMARK_RESULTS.md](benchmarks/BENCHMARK_RESULTS.md)。

## 环境与构建

- 华为 Atlas 300I Duo（Ascend 310P3 / `dav-m200`）与 CANN 9.x（`bisheng`、`aclnn`、`aclrt`）。
- CMake 3.16+、支持 C++17 与 OpenMP 的 GCC/G++、`ffmpeg` 与 `ffprobe`。
- Python 3.10+（`numpy`、`Pillow`、`safetensors`、`tokenizers`），仅用于离线权重打包与输入分词预处理。

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
bash scripts/build.sh
```

构建产物包括 `libh3_kernels.so`、`libh3_runtime.so`、`libh3_dit.so`、`libh3_m2.so`、主命令行程序 `./build/h3_ref2va_cli` 以及原生测试程序（`test_m0_kernels`、`test_m1_dit`、`test_m2_te_vae`）。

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

## 验证与贡献

提交代码前请运行 8 门禁脱敏与语法检查脚本：

```bash
bash scripts/check_sanitization.sh
```

开发流程、Ascend 310P3 核函数约束与评审清单详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 免责声明

本仓库仅包含推理引擎源码、核函数与辅助脚本，**不分发**任何模型权重、LoRA 适配器、分词器文件或第三方受版权保护的媒体素材。使用者需自行获取模型权重并遵守对应许可协议。
