#!/usr/bin/env bash
# Pack all MiniMax-H3 safetensors checkpoints into Ascend 310P3 .h3bin / .h3lora weights.
#
# Usage:
#   H3_HF_MODEL_DIR=/path/to/minimax-h3 H3_WEIGHTS_DIR=./weights ./scripts/pack_weights.sh
#   ./scripts/pack_weights.sh --model-dir /path/to/minimax-h3 --out-dir ./weights [--skip-dit] [--skip-lora] [--skip-m2]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${H3_HF_MODEL_DIR:-}"
OUT_DIR="${H3_WEIGHTS_DIR:-./weights}"
SKIP_DIT=0
SKIP_LORA=0
SKIP_M2=0

usage() {
  cat <<'EOF'
Usage: pack_weights.sh [options]
  --model-dir <dir>   Root directory containing diffusion_models/, loras/, text_encoders/, vae/
                      (or set H3_HF_MODEL_DIR)
  --out-dir <dir>     Output directory for .h3bin / .h3lora files
                      (or set H3_WEIGHTS_DIR, default: ./weights)
  --skip-dit          Skip DiT base weight packing
  --skip-lora         Skip online Turbo LoRA sidecar packing
  --skip-m2           Skip Qwen3-VL / Video VAE / Audio VAE packing
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --out-dir)   OUT_DIR="$2"; shift 2 ;;
    --skip-dit)  SKIP_DIT=1; shift ;;
    --skip-lora) SKIP_LORA=1; shift ;;
    --skip-m2)   SKIP_M2=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${MODEL_DIR}" ]]; then
  echo "[ERROR] --model-dir or H3_HF_MODEL_DIR is required." >&2
  usage
  exit 1
fi

mkdir -p "${OUT_DIR}"

if [[ "${SKIP_DIT}" -eq 0 ]]; then
  DIT_ST="$(ls "${MODEL_DIR}"/diffusion_models/*int8*convrot*.safetensors 2>/dev/null | head -n 1 || true)"
  if [[ -z "${DIT_ST}" ]]; then
    echo "[ERROR] No INT8 ConvRot DiT safetensors found under ${MODEL_DIR}/diffusion_models/" >&2
    exit 1
  fi
  echo "=== [1/3] Packing DiT INT8 ConvRot -> ${OUT_DIR}/h3_ref2va_turbo8_nz.h3bin ==="
  python3 "${SCRIPT_DIR}/pack_dit.py" \
    --dit "${DIT_ST}" \
    --out "${OUT_DIR}/h3_ref2va_turbo8_nz.h3bin"
fi

if [[ "${SKIP_LORA}" -eq 0 ]]; then
  LORA_ST="$(ls "${MODEL_DIR}"/loras/*turbo*.safetensors 2>/dev/null | head -n 1 || true)"
  if [[ -z "${LORA_ST}" ]]; then
    echo "[WARN] No Turbo LoRA safetensors found under ${MODEL_DIR}/loras/ — skipping sidecar pack."
  else
    echo "=== [2/3] Packing Online Turbo LoRA Sidecar -> ${OUT_DIR}/h3_turbo_v1_1_lora_fp16.h3lora ==="
    python3 "${SCRIPT_DIR}/pack_lora_sidecar.py" \
      --lora "${LORA_ST}" \
      --out "${OUT_DIR}/h3_turbo_v1_1_lora_fp16.h3lora"
  fi
fi

if [[ "${SKIP_M2}" -eq 0 ]]; then
  echo "=== [3/3] Packing Qwen3-VL-32B, Video VAE, and Audio VAE -> ${OUT_DIR}/ ==="
  python3 "${SCRIPT_DIR}/pack_m2_weights.py" \
    --kind all \
    --model-dir "${MODEL_DIR}" \
    --out-dir "${OUT_DIR}"
fi

echo "[pack_weights] ALL DONE -> ${OUT_DIR}"
ls -lh "${OUT_DIR}"
