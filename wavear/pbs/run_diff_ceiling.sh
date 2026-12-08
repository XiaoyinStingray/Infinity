#!/bin/bash
# D0b (diffusion): attribute the test-vs-val VAE-ceiling gap.  Interactive G121
# debug run -- NOT a PBS job.
#
#   ssh G121 bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/on_g121_ar.sh \
#       bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/run_diff_ceiling.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/e0_headroom/r02}
SPLIT=${SPLIT:-${EXP}/progvc720_split.json}
TEST_ROOT=${TEST_ROOT:-/gdata1/zhaojy/datasets/test}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
VAE=${VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${TORCH_EXTENSIONS_DIR}" "${OUT}" || true
cd "${REPO}" || exit 2

echo "[ceiling] repo=${REPO} out=${OUT}"
"${PY}" tools/diff_ceiling_check.py \
  --vae "${VAE}" \
  --split "${SPLIT}" \
  --test-root "${TEST_ROOT}" \
  --sets "${SETS:-hevc_b,uvg}" \
  --max-clips "${CLIPS:-3}" \
  --frames "${FRAMES:-33}" \
  --lpips --dists \
  --out "${OUT}/ceiling.json" > "${OUT}/run.log" 2>&1
STATUS=$?
echo "[ceiling] exit=${STATUS}"
tail -n 60 "${OUT}/run.log" 2>/dev/null
exit ${STATUS}
