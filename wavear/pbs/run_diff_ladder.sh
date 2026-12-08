#!/bin/bash
# D0: VAE-only rate ladder on the *test* sets (HEVC-B / UVG), v1 protocol
# (1080p YUV420 -> fps=16 -> 1280x720, T=33).
#
# Output: ${EXP}/diffusion/e0_headroom/<run>/ladder.{json,csv} + run.log
# This is a [diagnostic] measurement: no AR, no entropy coder, no bpp claim.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
VAE=${VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}
FFMPEG=${FFMPEG:-/gdata1/zhaojy/tools/ffmpeg/ffmpeg}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
TEST_ROOT=${TEST_ROOT:-/gdata1/zhaojy/datasets/test}
OUT=${OUT:-${EXP}/diffusion/e0_headroom/r01}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${TORCH_EXTENSIONS_DIR}" "${OUT}" || true
cd "${REPO}" || exit 2

echo "[diff-ladder] repo=${REPO}"
echo "[diff-ladder] out=${OUT}"
echo "[diff-ladder] py=${PY}"

"${PY}" tools/diff_vae_ladder.py \
  --vae "${VAE}" \
  --test-root "${TEST_ROOT}" \
  --sets "${SETS:-hevc_b,uvg}" \
  --max-clips "${CLIPS:-6}" \
  --frames "${FRAMES:-33}" \
  --fps "${FPS_OUT:-16}" \
  --k-tx "${K_TX:-1,3,5,7,9,11,13}" \
  --lpips --dists \
  --ffmpeg "${FFMPEG}" \
  --out "${OUT}/ladder.json" \
  --csv "${OUT}/ladder.csv" > "${OUT}/run.log" 2>&1
STATUS=$?
echo "[diff-ladder] exit=${STATUS}"
tail -n 40 "${OUT}/run.log" 2>/dev/null
exit ${STATUS}
