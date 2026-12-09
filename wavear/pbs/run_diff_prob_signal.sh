#!/bin/bash
# G0: probability signal from the E1 dump (GT bits + per-scale perceptual probe).
# Needs the frozen VAE only -- no 2B decode.  ~5-8 min on G121.
#   ssh G121 bash .../on_g121_ar.sh bash .../run_diff_prob_signal.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
ROOT=${ROOT:-${EXP}/diffusion/e1_arprofile/r01}
OUT=${OUT:-${EXP}/diffusion/e2_probcond/r01}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2

echo "[g0] root=${ROOT} out=${OUT} $(date -u +%FT%TZ)"
"${PY}" tools/diff_prob_signal.py --root "${ROOT}" --out "${OUT}/prob_signal.json" \
  2>&1 | tee "${OUT}/run.log" | tail -40
echo "[g0] exit=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
