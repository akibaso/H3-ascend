#!/usr/bin/env python3
"""
H3-ascend End-to-End Ref2VA / T2VA Benchmark Harness for Atlas 300I Duo (2x Ascend 310P3).

Python 3 stdlib only (zero external dependencies).
Runs `h3_ref2va_cli` across one or more (width, height, frames) presets while sampling
`npu-smi info` at 1 Hz in the background, then writes structured JSON + Markdown results.

Usage:
  python3 benchmarks/bench_e2e.py \
      --cli ./build/h3_ref2va_cli \
      --inputs-dir ./examples/work_demo \
      --out-dir ./bench_out \
      --presets 480x832x124,480x832x362
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NPU_MEM_RE = re.compile(r"\|\s*(\d+)\s+(\d+)\s+\|\s*[0-9a-fA-F:.]+\s+\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)")


def sample_npu_smi() -> List[Dict[str, int]]:
    """Query `npu-smi info` once and return per-die utilization & HBM usage (MB)."""
    try:
        out = subprocess.check_output(
            ["npu-smi", "info"], stderr=subprocess.DEVNULL, text=True, timeout=5
        )
    except Exception:
        return []
    dies: List[Dict[str, int]] = []
    for m in NPU_MEM_RE.finditer(out):
        dies.append(
            {
                "chip": int(m.group(1)),
                "device": int(m.group(2)),
                "aicore_pct": int(m.group(3)),
                "mem_used_mb": int(m.group(4)),
                "mem_total_mb": int(m.group(5)),
            }
        )
    return dies


class TelemetrySampler:
    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, Any]] = []

    def start(self) -> None:
        self._stop.clear()
        self.samples.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            dies = sample_npu_smi()
            if dies:
                self.samples.append({"t_s": round(time.monotonic() - t0, 2), "dies": dies})
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        peak_mem: Dict[int, int] = {}
        peak_core: Dict[int, int] = {}
        for s in self.samples:
            for d in s["dies"]:
                dev = d["device"]
                peak_mem[dev] = max(peak_mem.get(dev, 0), d["mem_used_mb"])
                peak_core[dev] = max(peak_core.get(dev, 0), d["aicore_pct"])
        return {
            "num_samples": len(self.samples),
            "peak_mem_mb_by_die": peak_mem,
            "peak_aicore_pct_by_die": peak_core,
        }


def parse_preset(spec: str) -> Tuple[int, int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 3:
        raise ValueError(f"Preset must be WxHxF (e.g. 480x832x124), got: {spec}")
    w, h, f = int(parts[0]), int(parts[1]), int(parts[2])
    if w <= 0 or h <= 0 or w % 32 != 0 or h % 32 != 0:
        raise ValueError(f"Width/height must be positive multiples of 32: {spec}")
    if f < 5:
        raise ValueError(f"Frames must be >= 5: {spec}")
    return w, h, f


def run_case(
    cli: Path,
    inputs_dir: Path,
    case_dir: Path,
    w: int,
    h: int,
    frames: int,
    steps: int,
    seed: int,
    shift_v: float,
    shift_a: float,
    extra_args: List[str],
    dry_run: bool,
) -> Dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = case_dir / f"bench_{w}x{h}_{frames}f_s{seed}.mp4"
    cmd = [
        str(cli),
        "--phase",
        "all",
        "--inputs-dir",
        str(inputs_dir),
        "--work-dir",
        str(case_dir),
        "--out-mp4",
        str(out_mp4),
        "--width",
        str(w),
        "--height",
        str(h),
        "--frames",
        str(frames),
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--shift-v",
        str(shift_v),
        "--shift-a",
        str(shift_a),
    ] + extra_args

    if dry_run:
        return {"preset": f"{w}x{h}x{frames}", "cmd": cmd, "dry_run": True}

    sampler = TelemetrySampler(interval_s=1.0)
    sampler.start()
    t0 = time.monotonic()
    log_path = case_dir / "bench.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = round(time.monotonic() - t0, 2)
    telemetry = sampler.stop()

    timing_json_path = case_dir / "timing.json"
    timing_data = {}
    if timing_json_path.exists():
        try:
            timing_data = json.loads(timing_json_path.read_text(encoding="utf-8"))
        except Exception:
            timing_data = {}

    return {
        "preset": f"{w}x{h}x{frames}",
        "width": w,
        "height": h,
        "frames": frames,
        "duration_s": round(frames / 24.0, 2),
        "steps": steps,
        "seed": seed,
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "timing": timing_data,
        "telemetry": telemetry,
        "out_mp4": str(out_mp4) if out_mp4.exists() else None,
        "log_path": str(log_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="H3-ascend End-to-End Ref2VA Benchmark Runner")
    ap.add_argument("--cli", type=Path, default=Path("./build/h3_ref2va_cli"))
    ap.add_argument("--inputs-dir", type=Path, required=True, help="Prepared Ref2VA inputs dir")
    ap.add_argument("--out-dir", type=Path, default=Path("./bench_out"))
    ap.add_argument(
        "--presets",
        type=str,
        default="480x832x124",
        help="Comma-separated WxHxF presets (e.g. 480x832x124,480x832x362)",
    )
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shift-v", type=float, default=12.0)
    ap.add_argument("--shift-a", type=float, default=3.0)
    ap.add_argument("--lora", type=str, default=os.environ.get("H3_LORA_PATH", ""))
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved commands without running")
    args = ap.parse_args()

    extra: List[str] = []
    if args.no_lora:
        extra.append("--no-lora")
    elif args.lora:
        extra.extend(["--lora", args.lora])

    presets = [parse_preset(p.strip()) for p in args.presets.split(",") if p.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for w, h, f in presets:
        case_dir = args.out_dir / f"{w}x{h}_{f}f_s{args.seed}"
        res = run_case(
            cli=args.cli,
            inputs_dir=args.inputs_dir,
            case_dir=case_dir,
            w=w,
            h=h,
            frames=f,
            steps=args.steps,
            seed=args.seed,
            shift_v=args.shift_v,
            shift_a=args.shift_a,
            extra_args=extra,
            dry_run=args.dry_run,
        )
        results.append(res)
        print(json.dumps(res, indent=2))

    summary_path = args.out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved summary -> {summary_path}")
    return 0 if all(r.get("returncode", 0) == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
