#!/usr/bin/env python3
"""
prepare_ref2va_inputs.py — Deterministic CPU-only input preprocessor for
MiniMax-H3 Ref2VA C++ NPU pipeline.

Produces bit-exact ComfyUI MiniMaxH3ReferenceToVideo + MiniMaxH3Tokenizer
inputs (no CUDA, no torch required — only tokenizers, Pillow, numpy):
  - input_ids.bin   INT64 [L_raw]:
      For each ref i=1..N: encode("<Picture i>: ") + [151652, 151655, 151653]
      Followed by encode(prompt) with add_special_tokens=False (NO chat template!)
  - img_<i>.bin     FP32 [H, W, 3] RGB in [0, 1]  (for Qwen3VL::encode_tokens)
  - ref_vae_<i>.bin FP32 [1, 3, 1, H, W] in [-1, 1] (for VideoVae::encode)
  - manifest.json   Exact shapes, latent dims, token IDs, and SHA-256s.
"""

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

VISION_START = 151652
VISION_END = 151653
IMAGE_PAD = 151655
CANVAS_MULTIPLE = 32
REF_IMAGE_SHORT_EDGE = 2048


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute_ref_size(w: int, h: int, target_w: int, target_h: int, mode: str):
    if mode == "match":
        scale = min(1.0, math.sqrt((target_w * target_h) / float(w * h)))
    elif mode == "max":
        scale = min(1.0, REF_IMAGE_SHORT_EDGE / float(min(w, h)))
    else:
        raise ValueError(f"Unknown ref_image_size mode: {mode}")
    tw = max(CANVAS_MULTIPLE, int(round(w * scale / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, int(round(h * scale / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)
    return tw, th


def main():
    ap = argparse.ArgumentParser(description="Prepare MiniMax-H3 Ref2VA inputs for C++ NPU pipeline")
    ap.add_argument("--prompt", default=None, help="Prompt text referencing <Picture 1..N>")
    ap.add_argument("--prompt-file", default=None, help="Path to UTF-8 text file containing prompt")
    ap.add_argument("--ref-images", nargs="*", default=[], help="Ordered reference image paths (Picture 1..N)")
    ap.add_argument("--width", type=int, default=768, help="Target video width (multiple of 32)")
    ap.add_argument("--height", type=int, default=1344, help="Target video height (multiple of 32)")
    ap.add_argument("--ref-image-size", choices=["match", "max"], default="match",
                    help="ComfyUI MiniMaxH3ReferenceToVideo ref_image_size mode")
    default_tok = os.environ.get("H3_TOKENIZER")
    if not default_tok and os.environ.get("H3_HF_MODEL_DIR"):
        default_tok = os.path.join(os.environ["H3_HF_MODEL_DIR"], "text_encoder", "tokenizer.json")
    ap.add_argument("--tokenizer", default=default_tok,
                    help="Path to Qwen3-VL tokenizer.json (or set H3_TOKENIZER / H3_HF_MODEL_DIR)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if not args.tokenizer:
        ap.error("--tokenizer is required (or set H3_TOKENIZER / H3_HF_MODEL_DIR)")

    try:
        from PIL import Image
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency ({exc}). Install with: pip install Pillow tokenizers numpy"
        ) from exc

    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read().strip()
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        ap.error("Provide --prompt or --prompt-file")

    os.makedirs(args.out_dir, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)

    # Exact ComfyUI MiniMaxH3Tokenizer sequence (no chat template)
    raw_ids = []
    for i in range(len(args.ref_images)):
        raw_ids.extend(tok.encode(f"<Picture {i + 1}>: ", add_special_tokens=False).ids)
        raw_ids.extend([VISION_START, IMAGE_PAD, VISION_END])
    raw_ids.extend(tok.encode(prompt, add_special_tokens=False).ids)

    ids_np = np.asarray(raw_ids, dtype=np.int64)
    ids_path = os.path.join(args.out_dir, "input_ids.bin")
    ids_bytes = ids_np.tobytes()
    with open(ids_path, "wb") as f:
        f.write(ids_bytes)

    images_meta = []
    for idx, src_path in enumerate(args.ref_images):
        pil = Image.open(src_path).convert("RGB")
        ow, oh = pil.size
        tw, th = compute_ref_size(ow, oh, args.width, args.height, args.ref_image_size)
        if (tw, th) != (ow, oh):
            pil = pil.resize((tw, th), Image.Resampling.LANCZOS)
        hwc = np.ascontiguousarray(np.asarray(pil, dtype=np.float32) / 255.0)  # [H, W, 3] in [0, 1]
        img_file = f"img_{idx}.bin"
        img_bytes = hwc.tobytes()
        with open(os.path.join(args.out_dir, img_file), "wb") as f:
            f.write(img_bytes)

        # Video VAE expects [1, 3, 1, H, W] FP32 in [-1, 1]
        nchw = np.ascontiguousarray((hwc.transpose(2, 0, 1) * 2.0 - 1.0)[None, :, None, :, :])
        vae_file = f"ref_vae_{idx}.bin"
        vae_bytes = nchw.tobytes()
        with open(os.path.join(args.out_dir, vae_file), "wb") as f:
            f.write(vae_bytes)

        images_meta.append({
            "index": idx,
            "picture_tag": f"<Picture {idx + 1}>",
            "source": os.path.abspath(src_path),
            "orig_width": ow,
            "orig_height": oh,
            "width": tw,
            "height": th,
            "latent_w": tw // 16,
            "latent_h": th // 16,
            "qwen_img_file": img_file,
            "qwen_img_shape": list(hwc.shape),
            "qwen_img_sha256": sha256_bytes(img_bytes),
            "vae_img_file": vae_file,
            "vae_img_shape": list(nchw.shape),
            "vae_img_sha256": sha256_bytes(vae_bytes),
        })

    manifest = {
        "prompt": prompt,
        "tokenizer": os.path.abspath(args.tokenizer),
        "target_width": args.width,
        "target_height": args.height,
        "ref_image_size": args.ref_image_size,
        "input_ids_file": "input_ids.bin",
        "input_ids_dtype": "INT64",
        "L_raw": int(len(raw_ids)),
        "input_ids_sha256": sha256_bytes(ids_bytes),
        "raw_token_ids": raw_ids,
        "num_refs": len(images_meta),
        "images": images_meta,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[prepare_ref2va_inputs] OK -> {args.out_dir} (L_raw={len(raw_ids)}, refs={len(images_meta)})")
    for m in images_meta:
        print(f"  {m['picture_tag']}: {m['orig_width']}x{m['orig_height']} -> {m['width']}x{m['height']} "
              f"(lat {m['latent_w']}x{m['latent_h']}) [{m['qwen_img_file']}, {m['vae_img_file']}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
