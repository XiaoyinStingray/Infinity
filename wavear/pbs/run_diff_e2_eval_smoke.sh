#!/bin/bash
# Eval-path smoke: run the trained smoke head on 2 E1 test runs.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
HEAD=${HEAD:-${EXP}/diffusion/_debug/e2_train_smoke/ckpt.pth}
OUT=${OUT:-${EXP}/diffusion/_debug/e2_eval_smoke}
export HOME=${HOME:-/gdata1/zhaojy}
cd "${REPO}" || exit 2
mkdir -p "${OUT}"
"${PY}" -u tools/diff_e2_eval.py --head "${HEAD}" --e1 "${EXP}/diffusion/e1_arprofile/r01" \
  --arms pmax,blind,oracle --limit 2 --out "${OUT}/eval.json" 2>&1 | tail -25
echo "[e2-eval-smoke] exit=${PIPESTATUS[0]}"
