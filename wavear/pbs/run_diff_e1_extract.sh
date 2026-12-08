#!/bin/bash
# E1 extraction runner (one process, one 2B load, one VAE encode per clip).
#   ssh ghead
#   cd /ghome/zhaojy/tasks/Infinity-diff
#   qsub -q batch wavear/pbs/diff_e1_extract.pbs
# Resume after a walltime hit: resubmit the same job (--skip-existing).
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/e1_arprofile/r01}
CKPT=${CKPT:-${EXP}/ar/v1_720p_probe/r01/ckpt_step1000.pth}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
K_TX=${K_TX:-4,6,8}
FRAMES=${FRAMES:-17}
CLIPS=${CLIPS:-"hevc_b:BasketballDrive,BQTerrace,Cactus uvg:Beauty,Bosphorus,HoneyBee"}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" "${EXP}/logs" || true
cd "${REPO}" || exit 2

if [ ! -f "${CKPT}" ]; then
  echo "[e1] missing checkpoint ${CKPT}" >&2
  exit 2
fi

echo "[e1] repo=${REPO}"
echo "[e1] ckpt=${CKPT}"
echo "[e1] out=${OUT}  k_tx=${K_TX} frames=${FRAMES}"
echo "[e1] start $(date -u +%FT%TZ)"

"${PY}" tools/diff_ar_extract.py \
  --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
  --ckpt "${CKPT}" \
  --frames "${FRAMES}" \
  --i-period 33 \
  --k-tx "${K_TX}" \
  --clips "${CLIPS}" \
  --out "${OUT}" \
  --skip-existing 2>&1 | tee "${OUT}/run.log"

echo "[e1] done $(date -u +%FT%TZ)"
