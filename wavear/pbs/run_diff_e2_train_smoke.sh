#!/bin/bash
# 20-step smoke of the E2 training loop on the 2-clip cache (G121).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
CACHE=${CACHE:-${EXP}/diffusion/_debug/e2_cache_smoke}
OUT=${OUT:-${EXP}/diffusion/_debug/e2_train_smoke}
export HOME=${HOME:-/gdata1/zhaojy}
cd "${REPO}" || exit 2
mkdir -p "${OUT}"
"${PY}" -u tools/diff_e2_train.py --cache "${CACHE}" --out "${OUT}" \
  --steps "${STEPS:-20}" --batch "${BATCH:-4}" --arm "${ARM:-pmax}" --mode "${MODE:-residual}" \
  2>&1 | tail -30
echo "[e2-smoke] exit=${PIPESTATUS[0]}"
