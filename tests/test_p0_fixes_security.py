#!/usr/bin/env python3
"""
Sprint 0 P0/P1 Security, Completeness & Packer Regression Suite (CPU-Only, zero NPU).

Covers:
  - H2  : Async stream sync before OpCache LRU eviction & workspace reallocation
  - H6  : Zero popen()/system() shell calls in csrc/; live CLI injection & '-flag' safety
  - H7  : Synthetic end-to-end scripts/pack_lora_sidecar.py test (Regular Hadamard H_256 + CRC32)
  - H8  : 8-gate sanitization script PASS + unified CMakeLists.txt targets
  - H9  : .h3cond atomic write (.tmp.<pid> + rename) & weight header fingerprint in cache key
  - H10 : manifest.json path-traversal rejection (live CLI + static) & escaped-quote handling
  - H11/H12 : Per-die lock split & h3_m2_common OpCache wiring check
"""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

PASS_CNT = 0
FAIL_CNT = 0


def record(case_id: str, desc: str, ok: bool, detail: str = "") -> None:
    global PASS_CNT, FAIL_CNT
    if ok:
        PASS_CNT += 1
        tag = "PASS"
    else:
        FAIL_CNT += 1
        tag = "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"[{tag}] {case_id}: {desc}{suffix}")


def read_text(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")


# ---- H2: Stream sync before LRU eviction / workspace free ----
def test_h2_stream_sync_contract() -> None:
    op_cache_cpp = read_text("csrc/runtime/op_cache.cpp")
    acl_env_cpp = read_text("csrc/runtime/acl_env.cpp")

    has_opcache_sync = bool(re.search(r"evict_sync_|set_evict_sync|sync_compute|aclrtSynchronizeStream|deferred|retire", op_cache_cpp))
    has_ws_sync = bool(re.search(r"sync_compute|aclrtSynchronizeStream", acl_env_cpp))
    record(
        "H2-static",
        "op_cache.cpp & acl_env.cpp synchronize compute stream (or defer free) before eviction/realloc",
        has_opcache_sync and has_ws_sync,
        f"op_cache_sync={has_opcache_sync}, acl_env_ws_sync={has_ws_sync}",
    )


# ---- H6: Zero shell execution (popen/system) & CLI injection safety ----
def test_h6_no_shell_and_cli_injection(cli_bin: str | None) -> None:
    bad_hits = []
    for p in sorted((REPO_ROOT / "csrc").rglob("*")):
        if p.suffix not in (".cpp", ".h", ".hpp", ".c"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in (r"\bpopen\s*\(", r"\bsystem\s*\(", r"\b_popen\s*\("):
            for m in re.finditer(pat, txt):
                line_no = txt[: m.start()].count("\n") + 1
                bad_hits.append(f"{p.relative_to(REPO_ROOT)}:{line_no}")
    record("H6a", "Zero popen()/system() shell invocations anywhere in csrc/", len(bad_hits) == 0,
           ", ".join(bad_hits))

    cli_cpp = read_text("csrc/cli/h3_ref2va_cli.cpp")
    has_execvp = "execvp(" in cli_cpp
    has_dash_guard = "normalize_ffmpeg_path" in cli_cpp or '"file:"' in cli_cpp
    record("H6b", "h3_ref2va_cli.cpp uses fork()+execvp() and '-' option-injection guard",
           has_execvp and has_dash_guard)

    if cli_bin and Path(cli_bin).exists():
        with tempfile.TemporaryDirectory(prefix="h3_h6_") as td:
            pwn_marker = Path(td) / "pwned_marker"
            evil_ref = f";touch {pwn_marker};.png"
            evil_ids = Path(td) / "ids.bin"
            np.array([1, 2, 3], dtype=np.int64).tofile(evil_ids)
            proc = subprocess.run(
                [
                    cli_bin,
                    "--phase", "encode",
                    "--input-ids", str(evil_ids),
                    "--ref-img", evil_ref,
                    "--work-dir", td,
                    "--out-mp4", str(Path(td) / "out.mp4"),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            no_exec = not pwn_marker.exists()
            record("H6c", "Live CLI rejects shell metacharacters in --ref-img with zero execution",
                   proc.returncode != 0 and no_exec, f"rc={proc.returncode}")

            # Leading-dash option injection test
            dash_ref = str(Path(td) / "-f")
            Path(dash_ref).write_bytes(b"not an image")
            proc2 = subprocess.run(
                [
                    cli_bin,
                    "--phase", "encode",
                    "--input-ids", str(evil_ids),
                    "--ref-img", "-f",
                    "--work-dir", td,
                    "--out-mp4", str(Path(td) / "out2.mp4"),
                ],
                cwd=td,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            record("H6d", "Live CLI safely handles leading-dash '-f' filename without option injection",
                   proc2.returncode != 0, f"rc={proc2.returncode}")


# ---- H7: Synthetic end-to-end scripts/pack_lora_sidecar.py verification ----
def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    dtype_map = {
        np.dtype(np.float16): "F16",
        np.dtype(np.float32): "F32",
    }
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        header[name] = {
            "dtype": dtype_map[arr_c.dtype],
            "shape": list(arr_c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def test_h7_pack_lora_sidecar() -> None:
    packer = REPO_ROOT / "scripts" / "pack_lora_sidecar.py"
    if not packer.exists():
        record("H7", "scripts/pack_lora_sidecar.py exists", False)
        return

    with tempfile.TemporaryDirectory(prefix="h3_h7_") as td:
        st_path = Path(td) / "mini_lora.safetensors"
        out_path = Path(td) / "mini_lora.h3lora"
        rng = np.random.default_rng(42)
        R, K, N = 32, 256, 64
        alpha_val = 2.0  # alpha/R = 2/32 = 0.0625 (Turbo v1.1 exact ratio!)
        A = rng.standard_normal((R, K)).astype(np.float16) * np.float16(0.1)
        B = rng.standard_normal((N, R)).astype(np.float16) * np.float16(0.1)
        write_safetensors(
            st_path,
            {
                "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": A,
                "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": B,
                "diffusion_model.blocks.0.attn.qkv_proj.alpha": np.array(alpha_val, dtype=np.float32),
            },
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(packer), "--lora", str(st_path), "--out", str(out_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not out_path.exists():
            record("H7", "pack_lora_sidecar.py packs synthetic safetensors -> .h3lora",
                   False, f"rc={proc.returncode} stderr={proc.stderr.strip()[:200]}")
            return

        data = out_path.read_bytes()
        magic, ver, n_tens, idx_off, idx_bytes, data_off, total_sz, hcrc, icrc = struct.unpack(
            "<8sIIQQQQII", data[:56]
        )
        hdr_ok = (
            magic == b"H3BIN001"
            and ver == 1
            and n_tens == 3
            and total_sz == len(data)
            and (zlib.crc32(data[:48]) & 0xFFFFFFFF) == hcrc
            and (zlib.crc32(data[idx_off : idx_off + idx_bytes]) & 0xFFFFFFFF) == icrc
        )
        # Verify payload CRCs + Regular Hadamard H_256 + B_T numerical equivalence
        tensors = {}
        crcs_ok = True
        for i in range(n_tens):
            off = idx_off + i * 200
            raw_name, dt, fmt, ndim, _, s0, s1, s2, s3, doff, dbytes, dcrc, _ = struct.unpack(
                "<128sIIII4qQQII", data[off : off + 200]
            )
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
            payload = data[doff : doff + dbytes]
            if (zlib.crc32(payload) & 0xFFFFFFFF) != dcrc:
                crcs_ok = False
            tensors[name] = (dt, fmt, (s0, s1, s2, s3)[:ndim], payload)

        # Analytical Regular Hadamard H_4^{\otimes 4} / 16
        H4 = np.array(
            [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            dtype=np.float32,
        )
        H16 = np.kron(H4, H4)
        H256 = np.kron(H16, H16) / 16.0

        # Unpack FRACTAL_NZ_B [K/32, R/16, 16, 32] -> [R, K]
        _, fmt_a, shape_a, raw_a = tensors["blocks.0.attn.qkv_proj.lora_A_rot.weight"]
        _, _, _, raw_s = tensors["blocks.0.attn.qkv_proj.lora_A_rot.weight_scale"]
        _, _, _, raw_bt = tensors["blocks.0.attn.qkv_proj.lora_B_T.weight"]

        nz = np.frombuffer(raw_a, dtype=np.int8).reshape(K // 32, R // 16, 16, 32)
        a_i8 = nz.transpose(1, 2, 0, 3).reshape(R, K)
        s_a = np.frombuffer(raw_s, dtype=np.float32)
        bt = np.frombuffer(raw_bt, dtype=np.float16).reshape(R, N)

        # Check end-to-end linear equivalence: (x @ H256) @ (a_i8 * s_a)^T @ bt == (alpha/R) * x @ A^T @ B^T
        x = rng.standard_normal((8, K)).astype(np.float32)
        ref_y = (alpha_val / R) * ((x @ A.astype(np.float32).T) @ B.astype(np.float32).T)
        rot_x = x @ H256
        a_deq = a_i8.astype(np.float32) * s_a[:, None]
        got_y = (rot_x @ a_deq.T) @ bt.astype(np.float32)
        cos = float(np.dot(ref_y.ravel(), got_y.ravel()) / (np.linalg.norm(ref_y) * np.linalg.norm(got_y) + 1e-12))
        bt_ok = np.allclose(bt, B.T, atol=1e-4)

        record(
            "H7",
            "pack_lora_sidecar.py Regular Hadamard H_256 + NZ-B + CRC32 + linear parity",
            hdr_ok and crcs_ok and fmt_a == 1 and bt_ok and cos >= 0.999,
            f"cos={cos:.6f}, bt_exact={bt_ok}, hdr={hdr_ok}, crcs={crcs_ok}",
        )


# ---- H8: 8-gate sanitization & unified CMake targets ----
def test_h8_sanitization_and_cmake() -> None:
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "check_sanitization.sh")],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    record("H8a", "scripts/check_sanitization.sh passes all 8 gates",
           proc.returncode == 0, proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip())

    cmake = read_text("CMakeLists.txt")
    required = ["h3_kernels", "h3_runtime", "h3_dit", "h3_m2", "h3_ref2va_cli",
                "test_m0_kernels", "test_m1_dit", "test_m2_te_vae"]
    missing = [t for t in required if t not in cmake]
    record("H8b", "CMakeLists.txt defines unified runtime/dit/m2/cli/test targets",
           len(missing) == 0, f"missing={missing}" if missing else "all core targets present")


# ---- H9: .h3cond weight header fingerprint & atomic rename ----
def test_h9_cache_fingerprint_and_atomic() -> None:
    qwen_cpp = read_text("csrc/models/h3_qwen3vl.cpp")
    cli_cpp = read_text("csrc/cli/h3_ref2va_cli.cpp")
    has_atomic = ".tmp." in qwen_cpp and ("rename(" in qwen_cpp or "fs::rename" in qwen_cpp)
    # Check whether CLI cache key incorporates weight header/fingerprint (not just prompt/images)
    has_weight_fp = bool(
        re.search(r"weight_fp|weight_fingerprint|header_crc32|qwen_weights.*sha|vvae_weights.*sha|weight_hash",
                  cli_cpp + "\n" + qwen_cpp, re.IGNORECASE)
    )
    record("H9a", "save_h3cond uses atomic .tmp.<pid> + rename", has_atomic)
    record("H9b", ".h3cond cache key incorporates Qwen/VAE weight fingerprint", has_weight_fp,
           "present" if has_weight_fp else "missing weight fingerprint in cache key")


# ---- H10: manifest.json path traversal & JSON escape handling ----
def test_h10_manifest_security(cli_bin: str | None) -> None:
    cli_cpp = read_text("csrc/cli/h3_ref2va_cli.cpp")
    has_rel_guard = "lexically_relative" in cli_cpp and "is_absolute()" in cli_cpp
    # Check if extract_json_string handles escaped quotes \"
    m = re.search(r"extract_json_string\s*\([^)]*\)\s*\{(.*?)\n\}", cli_cpp, re.DOTALL)
    body = m.group(1) if m else ""
    handles_escape = ("\\\\" in body) or ("'\\\\'" in body)
    record("H10a", "manifest.json image loader blocks absolute paths and '..' traversal", has_rel_guard)
    record("H10b", "extract_json_string handles escaped quotes (\\\") in JSON strings", handles_escape,
           "escape loop present" if handles_escape else "naive s.find('\"') breaks on escaped quotes")

    if cli_bin and Path(cli_bin).exists():
        with tempfile.TemporaryDirectory(prefix="h3_h10_") as td:
            td_p = Path(td)
            np.array([1, 2, 3], dtype=np.int64).tofile(td_p / "raw_ids.bin")
            for tag, bad_file in [("H10c", "../../etc/passwd"), ("H10d", "/etc/passwd")]:
                manifest = {"images": [{"file": bad_file, "height": 32, "width": 32}]}
                (td_p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                proc = subprocess.run(
                    [
                        cli_bin,
                        "--phase", "encode",
                        "--inputs-dir", str(td_p),
                        "--work-dir", str(td_p / "work"),
                        "--out-mp4", str(td_p / "out.mp4"),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=15,
                )
                rejected = proc.returncode != 0 and (
                    "escape" in proc.stderr.lower()
                    or "relative" in proc.stderr.lower()
                    or "absolute" in proc.stderr.lower()
                    or "traversal" in proc.stderr.lower()
                )
                record(tag, f"Live CLI rejects manifest.json path traversal ({bad_file})",
                       rejected, f"rc={proc.returncode} err={proc.stderr.strip()[:140]}")


# ---- H11/H12: Per-die OpAPI lock & h3_m2_common OpCache wiring ----
def test_h11_h12_concurrency_and_opcache() -> None:
    acl_h = read_text("csrc/runtime/acl_env.h")
    m2_cpp = read_text("csrc/models/h3_m2_common.cpp")
    has_per_die_lock = bool(re.search(r"opapi_mutex\s*\(\s*int|die_opapi_mutex|die_mutex", acl_h))
    m2_uses_opcache = "OpCache" in m2_cpp
    record("H12a", "acl_env.h provides per-die OpAPI mutex (unlocks dual-die concurrency)",
           has_per_die_lock)
    record("H12b", "h3_m2_common.cpp routes matmul/ops through OpCache", m2_uses_opcache)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sprint 0 P0/P1 security & completeness regression tests")
    ap.add_argument("--cli-bin", default=None, help="Optional path to compiled h3_ref2va_cli binary for live CLI tests")
    args = ap.parse_args()

    cli_bin = str(Path(args.cli_bin).resolve()) if args.cli_bin else None

    print("=== H3-ascend Sprint 0 P0/P1 Security & Completeness Suite (CPU-Only) ===")
    test_h2_stream_sync_contract()
    test_h6_no_shell_and_cli_injection(cli_bin)
    test_h7_pack_lora_sidecar()
    test_h8_sanitization_and_cmake()
    test_h9_cache_fingerprint_and_atomic()
    test_h10_manifest_security(cli_bin)
    test_h11_h12_concurrency_and_opcache()

    print(f"=== Summary: {PASS_CNT} PASS, {FAIL_CNT} FAIL ===")
    return 0 if FAIL_CNT == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
