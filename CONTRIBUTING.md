# Contributing to H3-Ascend

Thanks for contributing. Keep changes focused, preserve the public engine and CLI interfaces, and include a clear description of the behavior you changed and how you verified it.

## Development workflow

- Create a feature branch from `main` and keep each branch focused on a single change.
- Build with CMake and CANN 9.x on an Ascend 310P3 system (`dav-m200`). The native code uses C++17, OpenMP, and the Ascend C toolchain flags required by `kernels/`.
- Run `bash scripts/check_sanitization.sh` before submitting a change. It runs all 8 sanitization and hygiene gates (private addresses, internal hostnames, hardcoded paths, third-party media/IP names, secrets, oversized files, forbidden build/weight/media artifacts, and script syntax).
- Run `bash -n scripts/*.sh` and `python3 -m py_compile scripts/*.py` whenever modifying shell or Python utilities.
- Run the native unit tests (`test_m0_kernels`, `test_m1_dit`, `test_m2_te_vae`) on target hardware when touching runtime, kernel, or model code. Do not add performance numbers to documentation unless they were measured for the stated hardware and software configuration.

## Ascend 310P3 kernel and numerical constraints

Ascend C kernels and C++ model paths must respect target hardware limits and numerical stability invariants:

- `blockDim <= 8` and on-chip unified buffer (`UB`) budget `<= 240 KiB` per AI Core.
- No native BF16 assumption on `dav-m200`; keep compute paths in FP16/INT8/FP32 as designed, and preserve `NZ` fractal layouts required by `aclnnQuantMatmulV4`.
- Preserve the power-of-two FP16 PFA scaling invariants in the 50-layer DiT (`kResidualScale=256`, `kQKPreScale=0.25`, `kVScale=32`) to prevent FP16 attention saturation.
- Keep `cube_math = 1` (`ALLOW_FP32_DOWN_PRECISION`) on FP32 convolution/matmul paths that lack native FP32 Cube support on 310P3, and keep `S_pad` aligned to multiples of 128 on masked Qwen3-VL attention.
- Never replace the online FP16 `.h3lora` path with an unverified offline INT8 re-quantization merge; any alternative LoRA path must pass full 50-layer numerical verification against CPU PyTorch reference tensors.

Do not commit model weights, LoRA adapters, tokenizer files, generated binaries, `.h3cond` caches, or sample audio/video/image outputs.

## Review checklist

1. All C++ and kernel sources remain cleanly organized under `csrc/`, `kernels/`, `scripts/`, `tests/`, and `docs/`.
2. Environment variables (`H3_*`) and CLI options remain consistent with `README.md` and `README_zh.md`.
3. `bash scripts/check_sanitization.sh` passes with 0 hits across all 8 gates.
4. Documentation and tests describe only behavior that is implemented and verified.
