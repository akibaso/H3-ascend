#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

FAIL=0
report_fail() {
  echo "[FAIL] $1"
  FAIL=1
}

# Gate 1: Private / RFC1918 / Tailscale / overlay IPs
if grep -rnE --exclude-dir=.git --exclude=check_sanitization.sh \
    '(100\.116\.[0-9]+\.[0-9]+|192\.168\.[0-9]+\.[0-9]+|\b10\.[0-9]+\.[0-9]+\.[0-9]+\b|\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+\b)' .; then
  report_fail "Gate 1: Found private IP address"
fi

# Gate 2: Internal hostnames, usernames, domains, and service identifiers
if grep -rniE --exclude-dir=.git --exclude=check_sanitization.sh \
    '(atlas-npu|i\.lan|\belena\b|\bakiba\b|\bparadise\b|\balician\b|\bthinkr\b|pghkipy|lack\.money|2890\.ltd|npu-lab|redact-gw|aiccc|netbird)' .; then
  report_fail "Gate 2: Found internal hostname, username, email, or service identifier"
fi

# Gate 3: Hardcoded local / personal filesystem paths
if grep -rnE --exclude-dir=.git --exclude=check_sanitization.sh \
    '(/mnt/elena|/home/elena|/home/akiba|/data/gpu-ai|/data/models|/data/minimax-h3-npu|/data/comfyui-gpu|/data/npu-lab)' .; then
  report_fail "Gate 3: Found hardcoded local or personal filesystem path"
fi

# Gate 4: Third-party copyrighted character / anime IP / internal work-item references
if grep -rniE --exclude-dir=.git --exclude=check_sanitization.sh \
    '(\bsoyo\b|\bmygo\b|bang[[:space:]_-]*dream|\bsanzigen\b|\bbushiroad\b|\btsukinomori\b|bv1t47dzuepr|anon[[:space:]_-]*tokyo|item-418|item-422|item-423)' .; then
  report_fail "Gate 4: Found third-party media/IP name or internal work-item tag"
fi

# Gate 5: Secrets, API tokens, and private keys
if grep -rnE --exclude-dir=.git --exclude=check_sanitization.sh \
    '(-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16})' .; then
  report_fail "Gate 5: Found potential secret, API token, or private key"
fi

# Gate 6: Oversized files (> 1 MiB)
BIG_FILES="$(find . -path ./.git -prune -o -type f -size +1048576c -print)"
if [[ -n "${BIG_FILES}" ]]; then
  echo "${BIG_FILES}"
  report_fail "Gate 6: Found file(s) larger than 1 MiB"
fi

# Gate 7: Forbidden build / bytecode / binary / weight / media artifacts
BAD_EXT="$(find . -path ./.git -prune -o \( \
    -name '*.pyc' -o -name '*.pyo' -o -name '*.o' -o -name '*.a' -o -name '*.so' \
    -o -name '*.bin' -o -name '*.h3bin' -o -name '*.h3lora' -o -name '*.h3cond' \
    -o -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' \
    -o -name '*.mp4' -o -name '*.wav' -o -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' \
    -o -name '*.log' -o -name '*.bak' -o -name '__pycache__' \
  \) -print)"
if [[ -n "${BAD_EXT}" ]]; then
  echo "${BAD_EXT}"
  report_fail "Gate 7: Found forbidden binary, weight, media, or build artifacts"
fi

# Gate 8: Shell and Python syntax verification
shopt -s nullglob
SH_FILES=(scripts/*.sh)
if [[ "${#SH_FILES[@]}" -gt 0 ]]; then
  if ! bash -n "${SH_FILES[@]}"; then
    report_fail "Gate 8: Shell syntax check failed"
  fi
fi
PY_FILES=(scripts/*.py benchmarks/*.py)
if [[ "${#PY_FILES[@]}" -gt 0 ]]; then
  if ! python3 -m py_compile "${PY_FILES[@]}"; then
    report_fail "Gate 8: Python syntax check failed"
  fi
  rm -rf scripts/__pycache__ benchmarks/__pycache__
fi

if [[ "${FAIL}" -ne 0 ]]; then
  echo "[SANITIZATION] FAILED"
  exit 1
fi
echo "[SANITIZATION] PASS (0 hits across all 8 gates)"
