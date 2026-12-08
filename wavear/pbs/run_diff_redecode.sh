#!/bin/bash
# Debug: re-decode the old eval smoke stream with the fixed decode_stream and
# measure the effect of the state-prefix bug (see tools/diff_redecode_check.py).
#   ssh G121 bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/run_diff_redecode.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
SMOKE=${SMOKE:-${EXP}/ar/_debug/eval_smoke_1M}
OUT=${OUT:-${EXP}/diffusion/_debug/state_bug_delta/r01}
CKPT=${CKPT:-${EXP}/ar/v1_720p_probe/r01/ckpt_step250.pth}
CLIP=${CLIP:-/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv}
# OLD_RECON lets a second pass isolate the *next* fix (e.g. short/long)
OLD_RECON=${OLD_RECON:-${SMOKE}/recon.pt}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2

echo "[redecode] repo=${REPO} out=${OUT}"
"${PY}" tools/diff_redecode_check.py \
  --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
  --ckpt "${CKPT}" \
  --stream "${SMOKE}/stream.war2" \
  --old-recon "${OLD_RECON}" \
  --clip "${CLIP}" \
  --out "${OUT}/redecode.json" 2>&1 | tee "${OUT}/run.log" | tail -60
