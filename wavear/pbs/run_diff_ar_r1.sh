#!/bin/bash
# R1: matched-bpp truncation ladder on exactly the E1 clips (T=17), VAE only.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/e1_arprofile/r1/r01}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2
echo "[r1] out=${OUT} $(date -u +%FT%TZ)"
"${PY}" tools/diff_ar_r1.py --e1 "${EXP}/diffusion/e1_arprofile/r01" --out "${OUT}/r1.json" \
  2>&1 | tee "${OUT}/run.log" | tail -40
echo "[r1] exit=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
