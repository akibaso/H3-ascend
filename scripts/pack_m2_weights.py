#!/usr/bin/env python3
"""
MiniMax-H3 M2 weight packer (.safetensors -> .h3bin).

Packs the three M2 checkpoints into the exact .h3bin format defined by
runtime/weight_loader.h (64-byte H3BIN001 header, 200-byte tensor descriptors,
64-byte aligned payloads, IEEE CRC32):

  --kind qwen3vl   qwen3vl_32b_minimax_h3_int8_convrot.safetensors
                   -> weights/h3_qwen3vl_nz.h3bin
                   350 INT8 ConvRot-256 linear layers NZ-B pre-packed
                   (ViT blocks are BF16, converted to FP16).
  --kind video_vae minimax_h3_video_vae_int8_convrot.safetensors
                   -> weights/h3_video_vae_nz.h3bin
                   144 INT8 ConvRot-256 decoder linear layers NZ-B pre-packed;
                   FP16 encoder convs stay FP16, FP32 stays FP32.
  --kind audio_vae minimax_h3_audio_vae_fp32.safetensors
                   -> weights/h3_audio_vae_fp32.h3bin
                   All tensors FP32 as-is (decoder-only pack: encoder /
                   pre_block / mean_proj / logs_proj keys are dropped; they are
                   encode-side only). Kaiser-sinc up/down filters and
                   SnakeBeta alpha/beta are stored verbatim.

Rules (identical to tools/pack_h3_weights.py, which is NOT modified):
  - INT8 ".weight" with a sibling ".weight_scale" -> NZ-B pack with
    logical_shape (N, K) and a separate FP32 scale entry. K % 256 == 0 is
    guaranteed by ConvRot-256 checkpoints; NZ-B requires N % 16 == 0 and
    K % 32 == 0.
  - BF16 -> FP16 (310P3 has no BF16 Cube); F32 -> F32; F16 -> F16.
  - "*.comfy_quant" metadata tensors are skipped.

Only stdlib + numpy. Reads sources read-only (mmap, ACCESS_READ).
"""

import argparse
import json
import mmap
import os
import struct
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


def pack_generic(
    src_path: str,
    out_path: str,
    drop_predicate=None,
    expect_int8: Optional[int] = None,
):
    """Pack one safetensors file: INT8+scale pairs NZ-B, everything else ND.

    drop_predicate(name) -> True skips a key entirely (audio encoder-only keys).
    Returns (total_bytes, num_tensors, int8_layers).
    """
    t0 = time.time()
    with SafeTensorsFile(src_path) as st:
        selected = []
        for k in sorted(st.keys()):
            if k.endswith(".comfy_quant"):
                continue
            if drop_predicate is not None and drop_predicate(k):
                continue
            selected.append(k)

        int8_weights = set()
        for k in selected:
            if k.endswith(".weight") and st.get_info(k)["dtype"] == "I8":
                sc_k = k[:-len(".weight")] + ".weight_scale"
                if sc_k in st.tensors and sc_k in selected:
                    int8_weights.add(k)

        skip_keys = set()
        plan = []
        for k in selected:
            if k in skip_keys:
                continue
            if k in int8_weights:
                sc_k = k[:-len(".weight")] + ".weight_scale"
                skip_keys.add(sc_k)
                plan.append(("int8_linear", k, sc_k))
            else:
                plan.append(("nd", k, None))

        total_out = sum(2 if kind == "int8_linear" else 1 for kind, _, _ in plan)
        if expect_int8 is not None:
            assert len(int8_weights) == expect_int8, (
                f"{src_path}: expected {expect_int8} INT8 linear layers, found {len(int8_weights)}"
            )
        print(
            f"[pack_m2] {src_path} -> {out_path}\n"
            f"  INT8 linear layers: {len(int8_weights)}, output tensors: {total_out}"
        )

        writer = H3BinWriter(out_path, total_out)
        for idx, (kind, k, sc_k) in enumerate(plan):
            if kind == "int8_linear":
                w_i8 = st.read_array(k)
                s_w = st.read_array(sc_k).reshape(-1).astype(np.float32)
                N, K = w_i8.shape
                assert K % 256 == 0, f"{k}: ConvRot-256 requires K%256==0, got K={K}"
                writer.add_tensor(k, pack_nz_b_int8(w_i8), DTYPE_I8, FMT_FRACTAL_NZ_B,
                                   logical_shape=(N, K))
                writer.add_tensor(sc_k, s_w, DTYPE_F32, FMT_ND, logical_shape=(N,))
            else:
                dt_s = st.get_info(k)["dtype"]
                arr = st.read_array(k)
                # .h3bin descriptors hold at most 4 shape dims: 5D conv3d
                # weights [O, I, kt, kh, kw] are stored byte-identical with
                # logical shape (O*I, kt, kh, kw); consumers reshape to 5D.
                shape5 = None
                if arr.ndim == 5:
                    shape5 = (arr.shape[0] * arr.shape[1], arr.shape[2], arr.shape[3], arr.shape[4])
                if dt_s == "F32":
                    writer.add_tensor(k, arr.astype(np.float32), DTYPE_F32, FMT_ND, logical_shape=shape5)
                elif dt_s in ("F16", "BF16"):
                    writer.add_tensor(k, arr.astype(np.float16), DTYPE_F16, FMT_ND, logical_shape=shape5)
                elif dt_s == "I8":
                    writer.add_tensor(k, arr.astype(np.int8), DTYPE_I8, FMT_ND, logical_shape=shape5)
                elif dt_s == "I32":
                    writer.add_tensor(k, arr.astype(np.int32), DTYPE_I32, FMT_ND, logical_shape=shape5)
                elif dt_s == "U8":
                    writer.add_tensor(k, arr.astype(np.uint8), DTYPE_U8, FMT_ND, logical_shape=shape5)
                else:
                    writer.add_tensor(k, arr.astype(np.float32), DTYPE_F32, FMT_ND, logical_shape=shape5)
            if (idx + 1) % 200 == 0 or (idx + 1) == len(plan):
                print(f"  Progress: {idx + 1}/{len(plan)} ({time.time() - t0:.1f}s)")

        total_bytes = writer.finalize()
        print(
            f"[pack_m2] DONE: {out_path} ({total_bytes / (1024**2):.2f} MB, "
            f"{total_out} tensors, int8_layers={len(int8_weights)}, elapsed={time.time() - t0:.1f}s)"
        )
        return total_bytes, total_out, len(int8_weights)


def main():
    ap = argparse.ArgumentParser(description="Pack MiniMax-H3 M2 weights (Qwen3-VL / Video VAE / Audio VAE) into .h3bin")
    ap.add_argument("--kind", required=True, choices=["qwen3vl", "video_vae", "audio_vae", "all"])
    ap.add_argument("--weights-dir", "--model-dir", dest="weights_dir",
                    default=os.environ.get("H3_HF_MODEL_DIR"),
                    help="Root containing text_encoders/ and vae/ (or set H3_HF_MODEL_DIR)")
    ap.add_argument("--out-dir", default=os.environ.get("H3_WEIGHTS_DIR", "./weights"),
                    help="Output directory for .h3bin files (env: H3_WEIGHTS_DIR, default: ./weights)")
    args = ap.parse_args()

    if not args.weights_dir:
        ap.error("--weights-dir/--model-dir is required (or set H3_HF_MODEL_DIR)")
    os.makedirs(args.out_dir, exist_ok=True)
    wd, od = args.weights_dir, args.out_dir

    if args.kind in ("qwen3vl", "all"):
        pack_generic(
            os.path.join(wd, "text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
            os.path.join(od, "h3_qwen3vl_nz.h3bin"),
            expect_int8=350,
        )
    if args.kind in ("video_vae", "all"):
        pack_generic(
            os.path.join(wd, "vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
            os.path.join(od, "h3_video_vae_nz.h3bin"),
            expect_int8=144,
        )
    if args.kind in ("audio_vae", "all"):
        # Decoder-only: drop the DAC encoder + posterior heads (encode-side only).
        def _is_encode_side(k: str) -> bool:
            return (
                k.startswith("encoder.")
                or k.startswith("pre_block.")
                or k == "mean_proj.weight" or k == "mean_proj.bias"
                or k == "logs_proj.weight" or k == "logs_proj.bias"
            )
        pack_generic(
            os.path.join(wd, "vae", "minimax_h3_audio_vae_fp32.safetensors"),
            os.path.join(od, "h3_audio_vae_fp32.h3bin"),
            drop_predicate=_is_encode_side,
            expect_int8=0,
        )


if __name__ == "__main__":
    main()
