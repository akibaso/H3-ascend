#!/usr/bin/env bash
# Release build script for H3-ascend (Ascend 310P3 / CANN 9.x).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ENGINE_DIR}"

CANN_PKG="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}"
if [ -f "${CANN_PKG}/set_env.sh" ]; then
  set +u
  # shellcheck disable=SC1091
  source "${CANN_PKG}/set_env.sh"
  set -u
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

BUILD_DIR="${BUILD_DIR:-${ENGINE_DIR}/build}"
JOBS="${BUILD_JOBS:-$(nproc)}"
SOC_VERSION="${SOC_VERSION:-Ascend310P3}"

echo "[build] cmake configure (Release, SOC=${SOC_VERSION}) -> ${BUILD_DIR}"
cmake -S "${ENGINE_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSOC_VERSION="${SOC_VERSION}"

if [ -n "${BUILD_TARGETS:-}" ]; then
  # shellcheck disable=SC2086
  echo "[build] build targets: ${BUILD_TARGETS} (-j ${JOBS})"
  # Single cmake --build invocation avoids Ascend C ExternalProject re-linking kernel objects in place.
  cmake --build "${BUILD_DIR}" --target ${BUILD_TARGETS} -j "${JOBS}"
  echo "[build] done: ${BUILD_TARGETS}"
else
  echo "[build] build all targets (-j ${JOBS})"
  cmake --build "${BUILD_DIR}" -j "${JOBS}"
  echo "[build] done: all targets"
fi
