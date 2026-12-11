#!/bin/bash
# R1b: I frame full, P frames truncated.  Answers "one more P-frame scale".
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
ROOT=${ROOT:-${EXP}/diffusion/e1_arprofile/r02}
OUT=${OUT:-${ROOT}/r1_pframes/r01}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
export HOME=${HOME:-/gdata1/zhaojy}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "${REPO}" || exit 2
mkdir -p "${OUT}"
echo "[r1b] $(date -u +%FT%TZ)"
"${PY}" tools/diff_ar_r1_pframes.py --e1 "${ROOT}" --out "${OUT}/pframes.json" 2>&1 | tail -40
echo "[r1b] exit=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
