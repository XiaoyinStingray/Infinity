#!/bin/bash
# E1 analysis on the cluster tree (CPU only; needs torch to load the .pt dumps).
#   ssh G121 bash .../on_g121_ar.sh bash .../run_diff_e1_analysis.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
ROOT=${ROOT:-${EXP}/diffusion/e1_arprofile/r01}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}

export HOME=${HOME:-/gdata1/zhaojy}
cd "${REPO}" || exit 2
echo "[e1-analysis] root=${ROOT}"
"${PY}" tools/diff_ar_analysis.py --root "${ROOT}" --out "${ROOT}/analysis.json" 2>&1 | tail -30
echo "[e1-analysis] exit=$?"
