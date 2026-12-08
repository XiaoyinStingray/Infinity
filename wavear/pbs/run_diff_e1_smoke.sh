#!/bin/bash
# Gate 0 for the E1 extractor: random 0.06M trunk, 1 clip, T=5, one k_tx.
# Validates the whole loop (encode -> stream -> decode -> metrics -> files) and
# then the analyzer, without the 2B (720p cannot fit in 24G).
#   ssh G121 bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/on_g121_ar.sh \
#       bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/run_diff_e1_smoke.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/_debug/e0_harness/gate0}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2

echo "[e1-smoke] repo=${REPO} out=${OUT}"
"${PY}" tools/diff_ar_extract.py \
  --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
  --random --pn 0.06M \
  --frames 5 --i-period 33 --k-tx 4 \
  --clips "uvg:Beauty" \
  --out "${OUT}" 2>&1 | tee "${OUT}/run.log" | tail -30
echo "[e1-smoke] extract exit=$?"

echo "[e1-smoke] analysis"
"${PY}" tools/diff_ar_analysis.py --root "${OUT}" --out "${OUT}/analysis.json" 2>&1 | tail -25
echo "[e1-smoke] analysis exit=$?"

find "${OUT}" -maxdepth 4 -type f | sort | sed "s#${OUT}/##" | head -20
