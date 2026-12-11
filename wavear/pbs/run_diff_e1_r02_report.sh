#!/bin/bash
# r02: failure profile + matched-bpp R1 on the same 6 clips (CPU analysis + GPU ladder).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
ROOT=${ROOT:-${EXP}/diffusion/e1_arprofile/r02}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
export HOME=${HOME:-/gdata1/zhaojy}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "${REPO}" || exit 2
echo "[r02] analysis $(date -u +%FT%TZ)"
"${PY}" tools/diff_ar_analysis.py --root "${ROOT}" --out "${ROOT}/analysis.json" 2>&1 | tail -12
echo "[r02] r1 $(date -u +%FT%TZ)"
"${PY}" tools/diff_ar_r1.py --e1 "${ROOT}" --out "${ROOT}/r1/r01/r1.json" 2>&1 | tail -30
echo "[r02] done $(date -u +%FT%TZ)"
