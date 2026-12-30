#!/usr/bin/env python3
r"""
MiniMax-H3 Online Turbo LoRA Sidecar Packer (.safetensors -> .h3lora).

Packs MiniMax-H3 Turbo LoRA adapters into the H3BIN001 sidecar format loaded by
H3DiTEngine::load_lora() in csrc/models/h3_dit.cpp:

For each DiT linear module <mod> (e.g. blocks.0.attn.qkv_proj):
  - <mod>.lora_A_rot.weight       INT8  FRACTAL_NZ_B  logical [R, K]
      where A_rot = A @ block_diag(H_256), H_256 = (H_4^{\otimes 4}) / 16
      quantized per-out-channel (per-rank) symmetric INT8.
  - <mod>.lora_A_rot.weight_scale F32   ND            logical [R]
      equals s_A * (alpha / R) * strength (keeping B_T unscaled for FP16 headroom).
  - <mod>.lora_B_T.weight         F16   ND            logical [R, N]
      equals transpose(B) in FP16 for direct mm_fp16(lora_mid, B_T, trans_b=False).

Because the rotated activation q_i8 = Quant(X @ H_256) is already computed for
the base INT8 ConvRot GEMM, the sidecar reuses q_i8 directly on Cube with zero
extra rotation or quantization overhead and zero base-weight INT8 cancellation.

Pure stdlib + NumPy (zero PyTorch/safetensors dependency).
"""

import argparse
import os
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse exact H3BIN001 writer, SafeTensorsFile, Regular Hadamard H_256, and NZ-B packer.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from pack_dit import (  # noqa: E402
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_I8,
    FMT_FRACTAL_NZ_B,
    FMT_ND,
    H3_DESC_FMT,
    H3_MAGIC,
    H3BinWriter,
    SafeTensorsFile,
    convrot256_right,
    pack_nz_b_int8,
    quantize_per_channel_int8,
)

BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")


def strip_lora_prefix(key: str) -> str:
    for pfx in ("diffusion_model.", "model.diffusion_model.", "transformer."):
        if key.startswith(pfx):
            return key[len(pfx):]
    return key


def collect_lora_modules(
    st: SafeTensorsFile,
    max_blocks: Optional[int] = None,
    include_token_refiner: bool = False,
) -> List[Tuple[str, str, str, Optional[str]]]:
    """Return sorted list of (canonical_mod, a_key, b_key, alpha_key)."""
    by_mod: Dict[str, Dict[str, str]] = {}
    for k in st.keys():
        norm = strip_lora_prefix(k)
        if norm.endswith(".lora_A.weight"):
            mod = norm[: -len(".lora_A.weight")]
            by_mod.setdefault(mod, {})["a"] = k
        elif norm.endswith(".lora_B.weight"):
            mod = norm[: -len(".lora_B.weight")]
            by_mod.setdefault(mod, {})["b"] = k
        elif norm.endswith(".alpha"):
            mod = norm[: -len(".alpha")]
            by_mod.setdefault(mod, {})["alpha"] = k

    selected: List[Tuple[str, str, str, Optional[str]]] = []
    for mod in sorted(by_mod.keys()):
        entry = by_mod[mod]
        if "a" not in entry or "b" not in entry:
            continue
        if mod.startswith("token_refiner.") and not include_token_refiner:
            continue
        m = BLOCK_RE.match(mod)
        if m is not None:
            bidx = int(m.group(1))
            if max_blocks is not None and bidx >= max_blocks:
                continue
        elif not include_token_refiner:
            # Skip non-block modules unless explicitly requested.
            continue
        selected.append((mod, entry["a"], entry["b"], entry.get("alpha")))
    return selected


def pack_lora_sidecar(
    lora_path: str,
    out_path: str,
    strength: float = 1.0,
    max_blocks: Optional[int] = None,
    include_token_refiner: bool = False,
    verify_samples: int = 4,
) -> Tuple[int, int]:
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with SafeTensorsFile(lora_path) as st:
        mods = collect_lora_modules(st, max_blocks=max_blocks, include_token_refiner=include_token_refiner)
        if not mods:
            raise RuntimeError(f"No LoRA A/B pairs found in {lora_path}")

        total_tensors = len(mods) * 3
        print(
            f"[pack_lora_sidecar] Packing {len(mods)} modules ({total_tensors} tensors, "
            f"strength={strength}) -> {out_path}"
        )
        writer = H3BinWriter(out_path, total_tensors)
        rng = np.random.default_rng(0)
        min_cos = 1.0
        verified = 0

        for idx, (mod, a_key, b_key, alpha_key) in enumerate(mods):
            a_f32 = st.read_array(a_key).astype(np.float32)  # [R, K]
            b_f32 = st.read_array(b_key).astype(np.float32)  # [N, R]
            if a_f32.ndim != 2 or b_f32.ndim != 2:
                raise ValueError(f"Expected 2D LoRA weights for {mod}, got A={a_f32.shape}, B={b_f32.shape}")
            R, K = a_f32.shape
            N, R_b = b_f32.shape
            if R != R_b:
                raise ValueError(f"LoRA rank mismatch for {mod}: A={a_f32.shape}, B={b_f32.shape}")
            if (K % 256) != 0 or (R % 16) != 0:
                raise ValueError(f"LoRA dims incompatible with ConvRot256/NZ-B for {mod}: R={R}, K={K}")

            if alpha_key is not None:
                alpha = float(st.read_array(alpha_key).reshape(-1)[0])
            else:
                alpha = float(R)
            scale_ab = (alpha / float(R)) * float(strength)

            a_rot = convrot256_right(a_f32)
            q_a, s_a = quantize_per_channel_int8(a_rot)
            s_a_scaled = (s_a * scale_ab).astype(np.float32)
            w_a_nz = pack_nz_b_int8(q_a)
            b_t_f16 = np.ascontiguousarray(b_f32.T.astype(np.float16))  # [R, N]

            if verified < verify_samples:
                x = rng.normal(0.0, 1.0, size=(8, K)).astype(np.float32)
                y_ref = (x @ a_f32.T) @ (b_f32.T * scale_ab)
                x_rot = convrot256_right(x)
                y_sim = (x_rot @ (q_a.astype(np.float32) * s_a_scaled[:, None]).T) @ b_t_f16.astype(np.float32)
                cos = float(
                    np.dot(y_ref.ravel(), y_sim.ravel())
                    / (np.linalg.norm(y_ref) * np.linalg.norm(y_sim) + 1e-30)
                )
                min_cos = min(min_cos, cos)
                verified += 1

            writer.add_tensor(f"{mod}.lora_A_rot.weight", w_a_nz, DTYPE_I8, FMT_FRACTAL_NZ_B, logical_shape=(R, K))
            writer.add_tensor(f"{mod}.lora_A_rot.weight_scale", s_a_scaled, DTYPE_F32, FMT_ND, logical_shape=(R,))
            writer.add_tensor(f"{mod}.lora_B_T.weight", b_t_f16, DTYPE_F16, FMT_ND, logical_shape=(R, N))

            if (idx + 1) % 40 == 0 or (idx + 1) == len(mods):
                print(f"  Progress: {idx + 1}/{len(mods)} modules ({time.time() - t0:.1f}s)")

        total_bytes = writer.finalize()
        print(
            f"[pack_lora_sidecar] DONE: {out_path} ({total_bytes / (1024**2):.2f} MB, "
            f"{len(mods)} modules / {total_tensors} tensors, min_verify_cos={min_cos:.7f}, "
            f"elapsed={time.time() - t0:.2f}s)"
        )
        return total_bytes, total_tensors


def run_selftest(out_path: str) -> None:
    """Verify Regular Hadamard H_256 rotation + NZ-B packing + H3BIN001 round-trip."""
    rng = np.random.default_rng(42)
    R, K, N = 128, 5376, 5376
    alpha = 8.0
    scale_ab = alpha / float(R)
    a_f32 = rng.normal(0.0, 0.02, size=(R, K)).astype(np.float32)
    b_f32 = rng.normal(0.0, 0.02, size=(N, R)).astype(np.float32)

    a_rot = convrot256_right(a_f32)
    q_a, s_a = quantize_per_channel_int8(a_rot)
    s_a_scaled = (s_a * scale_ab).astype(np.float32)
    w_a_nz = pack_nz_b_int8(q_a)
    b_t_f16 = np.ascontiguousarray(b_f32.T.astype(np.float16))

    x = rng.normal(0.0, 1.0, size=(16, K)).astype(np.float32)
    y_ref = (x @ a_f32.T) @ (b_f32.T * scale_ab)
    x_rot = convrot256_right(x)
    y_sim = (x_rot @ (q_a.astype(np.float32) * s_a_scaled[:, None]).T) @ b_t_f16.astype(np.float32)
    cos = float(np.dot(y_ref.ravel(), y_sim.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_sim) + 1e-30))
    print(f"[selftest] Online LoRA sidecar ({N}x{K}, r={R}, alpha={alpha}): cos_sim={cos:.7f}")
    assert cos >= 0.9995, f"cos_sim {cos} < 0.9995"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = H3BinWriter(out_path, 3)
    writer.add_tensor("blocks.0.attn.out_proj.lora_A_rot.weight", w_a_nz, DTYPE_I8, FMT_FRACTAL_NZ_B, logical_shape=(R, K))
    writer.add_tensor("blocks.0.attn.out_proj.lora_A_rot.weight_scale", s_a_scaled, DTYPE_F32, FMT_ND, logical_shape=(R,))
    writer.add_tensor("blocks.0.attn.out_proj.lora_B_T.weight", b_t_f16, DTYPE_F16, FMT_ND, logical_shape=(R, N))
    sz = writer.finalize()

    # Validate binary header & descriptor table round-trip.
    with open(out_path, "rb") as f:
        hdr = f.read(64)
        magic, ver, n, meta_off, _ = struct.unpack_from("<8sIIQQ", hdr, 0)
        assert magic == H3_MAGIC and ver == 1 and n == 3
        f.seek(meta_off)
        names = [struct.unpack(H3_DESC_FMT, f.read(200))[0].split(b"\x00", 1)[0].decode() for _ in range(n)]
        assert names == [
            "blocks.0.attn.out_proj.lora_A_rot.weight",
            "blocks.0.attn.out_proj.lora_A_rot.weight_scale",
            "blocks.0.attn.out_proj.lora_B_T.weight",
        ]
    print(f"[selftest] Wrote & verified {out_path} ({sz / (1024**2):.2f} MB) successfully.")


def main():
    ap = argparse.ArgumentParser(
        description="Pack MiniMax-H3 Turbo LoRA (.safetensors) into online sidecar (.h3lora)"
    )
    ap.add_argument("--lora", type=str, help="Path to Turbo LoRA .safetensors (read-only)")
    ap.add_argument("--out", type=str, required=True, help="Output .h3lora path")
    ap.add_argument("--strength", type=float, default=1.0, help="LoRA strength multiplier (default: 1.0)")
    ap.add_argument("--max-blocks", type=int, default=None, help="Optional limit on DiT block index")
    ap.add_argument("--include-token-refiner", action="store_true",
                    help="Also include token_refiner LoRA tensors (unused by default)")
    ap.add_argument("--verify-samples", type=int, default=4,
                    help="Number of modules to numerically verify against dense FP32 LoRA (default: 4)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic H3-shape sidecar self-test")
    args = ap.parse_args()

    if args.self_test:
        run_selftest(args.out)
    else:
        if not args.lora:
            ap.error("--lora is required unless --self-test is specified")
        pack_lora_sidecar(
            args.lora,
            args.out,
            strength=args.strength,
            max_blocks=args.max_blocks,
            include_token_refiner=args.include_token_refiner,
            verify_samples=args.verify_samples,
        )


if __name__ == "__main__":
    main()
