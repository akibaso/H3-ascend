#!/usr/bin/env python3
"""
MiniMax-H3 INT8 ConvRot-256 Weight Packer (.safetensors -> .h3bin).

Features:
  - Pure stdlib + NumPy safetensors reader (zero PyTorch/safetensors dependency).
  - Offline Path A rotated-space Turbo LoRA merge:
      W_rot_merged = W_rot_i8 * s_w + (alpha / r) * (B @ (A @ H_blk))
      re-quantized per-out-channel symmetric INT8.
  - Offline FRACTAL_NZ (NZ-B) pre-packing: [N, K] -> {K/32, N/16, 16, 32}.
  - Writes 64-byte aligned .h3bin binary with header, index, and per-tensor IEEE CRC32.
  - Built-in Path A numerical verification (cos_sim >= 0.9999 vs dense FP32 LoRA merge).
"""

import argparse
import json
import mmap
import os
import struct
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

# Must match runtime/weight_loader.h
H3_MAGIC = b"H3BIN001"
H3_VERSION = 1
H3_HEADER_FMT = "<8sIIQQQQII2I"  # 64 bytes
H3_DESC_FMT = "<128sIIII4qQQII"   # 200 bytes

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_I8 = 3
DTYPE_I32 = 4
DTYPE_U8 = 5

FMT_ND = 0
FMT_FRACTAL_NZ_B = 1

assert struct.calcsize(H3_HEADER_FMT) == 64
assert struct.calcsize(H3_DESC_FMT) == 200


def build_regular_hadamard_256() -> np.ndarray:
    r"""Build exact Regular Hadamard H_256 = (H_4^{\otimes 4}) / 16 (symmetric orthogonal)."""
    h4 = np.array(
        [
            [ 1.0,  1.0,  1.0, -1.0],
            [ 1.0,  1.0, -1.0,  1.0],
            [ 1.0, -1.0,  1.0,  1.0],
            [-1.0,  1.0,  1.0,  1.0],
        ],
        dtype=np.float32,
    )
    h16 = np.kron(h4, h4)
    h256 = np.kron(h16, h16) * (1.0 / 16.0)
    return np.ascontiguousarray(h256, dtype=np.float32)


H256_F32 = build_regular_hadamard_256()


def convrot256_right(mat: np.ndarray) -> np.ndarray:
    """Apply block-diagonal H_256 on the right: mat @ H_blk (mat shape [..., K], K % 256 == 0)."""
    orig_shape = mat.shape
    K = orig_shape[-1]
    assert K % 256 == 0, f"K={K} must be divisible by 256"
    m2d = mat.reshape(-1, K // 256, 256).astype(np.float32, copy=False)
    rot = np.einsum("mgk,kj->mgj", m2d, H256_F32, optimize=True)
    return rot.reshape(orig_shape).astype(np.float32, copy=False)


def pack_nz_b_int8(w_nk: np.ndarray) -> np.ndarray:
    """Pack [N, K] row-major INT8 into Ascend 310P3 FRACTAL_NZ (NZ-B) {K/32, N/16, 16, 32}."""
    assert w_nk.dtype == np.int8 and w_nk.ndim == 2
    N, K = w_nk.shape
    assert N % 16 == 0 and K % 32 == 0, f"NZ-B requires N%16==0, K%32==0; got ({N}, {K})"
    return np.ascontiguousarray(
        w_nk.reshape(N // 16, 16, K // 32, 32).transpose(2, 0, 1, 3)
    )


def bf16_bytes_to_f32(raw: memoryview, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


class SafeTensorsFile:
    """Zero-copy mmap reader for .safetensors files using stdlib + NumPy."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._data_base = 8 + header_len
        meta = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
        self.metadata = meta.pop("__metadata__", {})
        self.tensors: Dict[str, dict] = meta

    def close(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                import gc
                gc.collect()
                try:
                    self._mm.close()
                except BufferError:
                    pass
            self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def keys(self):
        return self.tensors.keys()

    def get_info(self, name: str) -> dict:
        return self.tensors[name]

    def read_array(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        dtype_s = info["dtype"]
        shape = tuple(info["shape"])
        s0, s1 = info["data_offsets"]
        raw = memoryview(self._mm)[self._data_base + s0 : self._data_base + s1]
        try:
            if dtype_s == "BF16":
                return bf16_bytes_to_f32(raw, shape)
            dt_map = {
                "F32": np.float32,
                "F16": np.float16,
                "I8": np.int8,
                "I32": np.int32,
                "U8": np.uint8,
                "I64": np.int64,
            }
            if dtype_s not in dt_map:
                raise ValueError(f"Unsupported safetensors dtype {dtype_s} for {name}")
            return np.frombuffer(raw, dtype=dt_map[dtype_s]).reshape(shape).copy()
        finally:
            raw.release()


def quantize_per_channel_int8(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-out-channel symmetric INT8 quantization matching comfy_kitchen/H3."""
    amax = np.max(np.abs(w_f32), axis=1)
    scale = np.maximum(amax / 127.0, 1e-30).astype(np.float32)
    q = np.clip(np.rint(w_f32 / scale[:, None]), -128.0, 127.0).astype(np.int8)
    return q, scale


def merge_lora_path_a_int8(
    w_rot_i8: np.ndarray,
    w_scale_f32: np.ndarray,
    lora_a_f32: np.ndarray,
    lora_b_f32: np.ndarray,
    alpha: float,
    verify: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float]]]:
    """
    Path A rotated-space LoRA merge:
      W_rot_merged = W_rot_i8 * s_w + (alpha / r) * (B @ (A @ H_blk))
      Re-quantize per-out-channel symmetric INT8.
    If verify=True, also compares against exact dense FP32 LoRA merge:
      W_dense_ref = (W_rot_i8 * s_w) @ H_blk + (alpha / r) * (B @ A)
    """
    N, K = w_rot_i8.shape
    r = lora_a_f32.shape[0]
    assert lora_a_f32.shape == (r, K), f"lora_A shape {lora_a_f32.shape} != ({r}, {K})"
    assert lora_b_f32.shape == (N, r), f"lora_B shape {lora_b_f32.shape} != ({N}, {r})"

    s_w = w_scale_f32.reshape(N).astype(np.float32)
    w_rot = w_rot_i8.astype(np.float32) * s_w[:, None]
    lora_scale = float(alpha) / float(r)

    a_rot = convrot256_right(lora_a_f32)
    delta_rot = (lora_b_f32.astype(np.float32, copy=False) @ a_rot) * lora_scale
    w_rot_merged = w_rot + delta_rot

    q_new, s_new = quantize_per_channel_int8(w_rot_merged)

    metrics = None
    if verify:
        # Compare unrotated (dense) reconstructed merged weight against dense FP32 ground truth
        w_dense_ref = convrot256_right(w_rot) + (lora_b_f32.astype(np.float32) @ lora_a_f32.astype(np.float32)) * lora_scale
        w_dense_got = convrot256_right(q_new.astype(np.float32) * s_new[:, None])
        diff = np.abs(w_dense_got - w_dense_ref)
        max_err = float(np.max(diff))
        num = float(np.dot(w_dense_got.ravel().astype(np.float64), w_dense_ref.ravel().astype(np.float64)))
        den = float(np.linalg.norm(w_dense_got.ravel().astype(np.float64)) * np.linalg.norm(w_dense_ref.ravel().astype(np.float64)))
        cos_sim = num / max(den, 1e-30)
        metrics = (cos_sim, max_err)

    return q_new, s_new, metrics


class H3BinWriter:
    """Streaming writer for 64-byte aligned .h3bin archives with IEEE CRC32."""

    def __init__(self, path: str, num_tensors: int):
        self.path = path
        self.num_tensors = num_tensors
        self.index_offset = 64
        self.index_bytes = num_tensors * 200
        self.data_offset = (self.index_offset + self.index_bytes + 63) & ~63
        self.descs: List[bytes] = []
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "wb")
        # Reserve header + index + alignment padding
        self._f.seek(self.data_offset)
        self._cursor = self.data_offset

    def add_tensor(
        self,
        name: str,
        arr: np.ndarray,
        h3_dtype: int,
        h3_format: int,
        logical_shape: Optional[Tuple[int, ...]] = None,
    ):
        name_b = name.encode("utf-8")
        if len(name_b) >= 128:
            raise ValueError(f"Tensor name exceeds 127 bytes: {name}")
        name_padded = name_b + b"\x00" * (128 - len(name_b))

        raw = np.ascontiguousarray(arr).tobytes()
        crc = zlib.crc32(raw) & 0xFFFFFFFF

        # Align to 64 bytes
        pad = (64 - (self._cursor & 63)) & 63
        if pad:
            self._f.write(b"\x00" * pad)
            self._cursor += pad

        offset = self._cursor
        self._f.write(raw)
        self._cursor += len(raw)

        lshape = logical_shape if logical_shape is not None else arr.shape
        ndim = len(lshape)
        assert 1 <= ndim <= 4, f"ndim {ndim} out of [1,4] for {name}"
        sh4 = [int(lshape[i]) if i < ndim else 0 for i in range(4)]

        desc = struct.pack(
            H3_DESC_FMT,
            name_padded,
            h3_dtype,
            h3_format,
            ndim,
            0,
            sh4[0], sh4[1], sh4[2], sh4[3],
            offset,
            len(raw),
            crc,
            0,
        )
        self.descs.append(desc)

    def finalize(self) -> int:
        assert len(self.descs) == self.num_tensors, (
            f"Expected {self.num_tensors} tensors, got {len(self.descs)}"
        )
        total_size = self._cursor
        index_blob = b"".join(self.descs)
        index_crc = zlib.crc32(index_blob) & 0xFFFFFFFF

        hdr_prefix = struct.pack(
            "<8sIIQQQQ",
            H3_MAGIC,
            H3_VERSION,
            self.num_tensors,
            self.index_offset,
            self.index_bytes,
            self.data_offset,
            total_size,
        )
        assert len(hdr_prefix) == 48
        header_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
        full_header = hdr_prefix + struct.pack("<II2I", header_crc, index_crc, 0, 0)
        assert len(full_header) == 64

        self._f.seek(0)
        self._f.write(full_header)
        self._f.seek(self.index_offset)
        self._f.write(index_blob)
        self._f.close()
        return total_size


def find_lora_keys(lora_st: SafeTensorsFile, base_weight_key: str) -> Optional[Tuple[str, str, str]]:
    """Find matching (lora_A, lora_B, alpha) keys in ComfyUI LoRA safetensors."""
    stem = base_weight_key[:-len(".weight")]
    for prefix in ("diffusion_model.", ""):
        ka = f"{prefix}{stem}.lora_A.weight"
        kb = f"{prefix}{stem}.lora_B.weight"
        kal = f"{prefix}{stem}.alpha"
        if ka in lora_st.tensors and kb in lora_st.tensors:
            return ka, kb, kal
    return None


def pack_dit(
    dit_path: str,
    out_path: str,
    lora_path: Optional[str] = None,
    max_blocks: Optional[int] = None,
    verify_samples: int = 4,
):
    t0 = time.time()
    lora_st = SafeTensorsFile(lora_path) if lora_path else None
    try:
        with SafeTensorsFile(dit_path) as dit_st:
            # Filter keys (skip comfy_quant metadata tensors; optionally limit blocks)
            selected_keys = []
            for k in sorted(dit_st.keys()):
                if k.endswith(".comfy_quant"):
                    continue
                if max_blocks is not None and k.startswith("blocks."):
                    blk_id = int(k.split(".")[1])
                    if blk_id >= max_blocks:
                        continue
                selected_keys.append(k)

            # Identify INT8 linear weights that have matching weight_scale
            int8_weights = set()
            for k in selected_keys:
                if k.endswith(".weight") and dit_st.get_info(k)["dtype"] == "I8":
                    sc_k = k[:-len(".weight")] + ".weight_scale"
                    if sc_k in dit_st.tensors:
                        int8_weights.add(k)

            # Build list of output entries (scale keys written right after merged weight)
            skip_keys = set()
            plan = []
            for k in selected_keys:
                if k in skip_keys:
                    continue
                if k in int8_weights:
                    sc_k = k[:-len(".weight")] + ".weight_scale"
                    skip_keys.add(sc_k)
                    plan.append(("int8_linear", k, sc_k))
                else:
                    plan.append(("nd", k, None))

            total_out_tensors = sum(2 if kind == "int8_linear" else 1 for kind, _, _ in plan)
            print(
                f"[pack_h3_weights] Source: {dit_path}\n"
                f"  LoRA: {lora_path or None}\n"
                f"  INT8 linear layers: {len(int8_weights)}, total output tensors: {total_out_tensors}"
            )

            writer = H3BinWriter(out_path, total_out_tensors)
            verified_count = 0
            min_cos = 1.0
            merged_int8 = 0
            merged_fp16 = 0

            for idx, (kind, k, sc_k) in enumerate(plan):
                if kind == "int8_linear":
                    w_i8 = dit_st.read_array(k)
                    s_w = dit_st.read_array(sc_k).reshape(-1).astype(np.float32)
                    N, K = w_i8.shape

                    lora_keys = find_lora_keys(lora_st, k) if lora_st else None
                    if lora_keys is not None:
                        ka, kb, kal = lora_keys
                        a_f32 = lora_st.read_array(ka)
                        b_f32 = lora_st.read_array(kb)
                        alpha = float(lora_st.read_array(kal).item()) if kal in lora_st.tensors else float(a_f32.shape[0])
                        do_verify = verified_count < verify_samples
                        w_i8, s_w, metrics = merge_lora_path_a_int8(
                            w_i8, s_w, a_f32, b_f32, alpha, verify=do_verify
                        )
                        merged_int8 += 1
                        if metrics is not None:
                            cos_sim, max_err = metrics
                            min_cos = min(min_cos, cos_sim)
                            verified_count += 1
                            print(
                                f"  [Path A Verify] {k} ({N}x{K}, r={a_f32.shape[0]}, alpha={alpha:.1f}): "
                                f"cos_sim={cos_sim:.7f} max_abs_err={max_err:.6e}"
                            )
                            if cos_sim < 0.9999:
                                raise RuntimeError(f"Path A LoRA merge accuracy gate failed on {k}: cos_sim={cos_sim}")

                    w_nz = pack_nz_b_int8(w_i8)
                    writer.add_tensor(k, w_nz, DTYPE_I8, FMT_FRACTAL_NZ_B, logical_shape=(N, K))
                    writer.add_tensor(sc_k, s_w.astype(np.float32), DTYPE_F32, FMT_ND, logical_shape=(N,))
                else:
                    info = dit_st.get_info(k)
                    dt_s = info["dtype"]
                    arr = dit_st.read_array(k)
                    # Optional LoRA merge for dense BF16/FP16 layers (e.g. token_refiner)
                    if k.endswith(".weight") and arr.ndim == 2 and lora_st is not None:
                        lora_keys = find_lora_keys(lora_st, k)
                        if lora_keys is not None:
                            ka, kb, kal = lora_keys
                            a_f32 = lora_st.read_array(ka)
                            b_f32 = lora_st.read_array(kb)
                            alpha = float(lora_st.read_array(kal).item()) if kal in lora_st.tensors else float(a_f32.shape[0])
                            arr = arr.astype(np.float32) + (alpha / float(a_f32.shape[0])) * (b_f32 @ a_f32)
                            merged_fp16 += 1

                    if dt_s == "F32":
                        writer.add_tensor(k, arr.astype(np.float32), DTYPE_F32, FMT_ND)
                    elif dt_s in ("F16", "BF16"):
                        # Convert BF16 -> FP16 for Ascend 310P3 (Cube has no BF16)
                        writer.add_tensor(k, arr.astype(np.float16), DTYPE_F16, FMT_ND)
                    elif dt_s == "I8":
                        writer.add_tensor(k, arr.astype(np.int8), DTYPE_I8, FMT_ND)
                    elif dt_s == "I32":
                        writer.add_tensor(k, arr.astype(np.int32), DTYPE_I32, FMT_ND)
                    elif dt_s == "U8":
                        writer.add_tensor(k, arr.astype(np.uint8), DTYPE_U8, FMT_ND)
                    else:
                        writer.add_tensor(k, arr.astype(np.float32), DTYPE_F32, FMT_ND)

                if (idx + 1) % 100 == 0 or (idx + 1) == len(plan):
                    print(f"  Progress: {idx + 1}/{len(plan)} items ({time.time() - t0:.1f}s)")

            total_bytes = writer.finalize()
            print(
                f"[pack_h3_weights] DONE: {out_path} ({total_bytes / (1024**2):.2f} MB, "
                f"{total_out_tensors} tensors, merged_int8={merged_int8}, merged_fp16={merged_fp16}, "
                f"min_verify_cos_sim={min_cos:.7f}, elapsed={time.time() - t0:.2f}s)"
            )
    finally:
        if lora_st is not None:
            lora_st.close()


def run_synthetic_selftest(out_path: str):
    """Verify Path A LoRA merge + NZ-B packing + .h3bin CRC32 on H3-shaped synthetic tensors."""
    rng = np.random.default_rng(42)
    N, K, r = 5376, 5376, 128
    # Simulate dense base weight -> rotate -> quantize to INT8 ConvRot
    w_dense = rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)
    w_rot_orig = convrot256_right(w_dense)
    w_i8, s_w = quantize_per_channel_int8(w_rot_orig)

    lora_a = rng.normal(0.0, 0.02, size=(r, K)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.02, size=(N, r)).astype(np.float32)
    alpha = float(r)

    q_new, s_new, metrics = merge_lora_path_a_int8(w_i8, s_w, lora_a, lora_b, alpha, verify=True)
    cos_sim, max_err = metrics
    print(f"[selftest] Path A merge ({N}x{K}, r={r}): cos_sim={cos_sim:.7f}, max_abs_err={max_err:.6e}")
    assert cos_sim >= 0.9999, f"cos_sim {cos_sim} < 0.9999"

    w_nz = pack_nz_b_int8(q_new)
    w_norm = rng.normal(1.0, 0.05, size=(K,)).astype(np.float16)

    writer = H3BinWriter(out_path, 3)
    writer.add_tensor("blocks.0.attn.out_proj.weight", w_nz, DTYPE_I8, FMT_FRACTAL_NZ_B, logical_shape=(N, K))
    writer.add_tensor("blocks.0.attn.out_proj.weight_scale", s_new, DTYPE_F32, FMT_ND, logical_shape=(N,))
    writer.add_tensor("blocks.0.norm1.weight", w_norm, DTYPE_F16, FMT_ND, logical_shape=(K,))
    sz = writer.finalize()
    print(f"[selftest] Wrote {out_path} ({sz / (1024**2):.2f} MB) successfully.")


def main():
    ap = argparse.ArgumentParser(
        description="Pack MiniMax-H3 DiT INT8 ConvRot base weights (.safetensors -> NZ-B .h3bin + CRC32). "
                    "For Turbo v1.1 LoRA, pack a separate online sidecar with scripts/pack_lora_sidecar.py."
    )
    ap.add_argument("--dit", type=str, help="Path to DiT INT8 ConvRot .safetensors (read-only)")
    ap.add_argument("--lora", type=str, default=None,
                    help="DEPRECATED: offline INT8 LoRA merge suffers quantization loss; "
                         "use scripts/pack_lora_sidecar.py + --lora *.h3lora at runtime instead.")
    ap.add_argument("--allow-legacy-offline-lora", action="store_true",
                    help="Explicitly allow deprecated offline INT8 LoRA merge for debugging only")
    ap.add_argument("--out", type=str, required=True, help="Output .h3bin path")
    ap.add_argument("--max-blocks", type=int, default=None, help="Optional limit on DiT blocks to pack (e.g. 2 for smoke test)")
    ap.add_argument("--verify-samples", type=int, default=4, help="Number of merged INT8 layers to verify against dense FP32 LoRA merge")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic H3-shape Path A + .h3bin self-test")
    args = ap.parse_args()

    if args.self_test:
        run_synthetic_selftest(args.out)
    else:
        if not args.dit:
            ap.error("--dit is required unless --self-test is specified")
        if args.lora and not args.allow_legacy_offline_lora:
            ap.error(
                "Offline INT8 LoRA merge is deprecated because the Turbo LoRA delta is dominated by "
                "INT8 base quantization step size. Pack base DiT without --lora, then run "
                "`python3 scripts/pack_lora_sidecar.py --lora <lora.safetensors> --out <out.h3lora>` "
                "and pass `--lora <out.h3lora>` to h3_ref2va_cli. "
                "(Pass --allow-legacy-offline-lora only for ablation debugging.)"
            )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        pack_dit(args.dit, args.out, args.lora, args.max_blocks, args.verify_samples)


if __name__ == "__main__":
    main()
