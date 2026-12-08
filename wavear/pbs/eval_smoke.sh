#!/bin/bash
# G121 smoke of wavear.eval: 1 UVG clip at pn=0.25M with a real ckpt.
# Then re-decodes from the saved stream (decode-only) and compares recon.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
CKPT="${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r01/ckpt_step250.pth}"
OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/eval_smoke_025}"
CLIP="${CLIP:-/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv}"
ARGS=(
  --model-args "${REPO}/wavear/pbs/model_args_2b.json"
  --ckpt "${CKPT}"
  --clip "${CLIP}"
  --source-fps 120 --fps 16 --source-height 1080 --source-width 1920
  --height 384 --width 688 --frames 17 --k-tx 4 --i-period 33
  --pn 0.25M --out "${OUT}"
)
echo "== encode+decode =="
"${PY}" -u -m wavear.eval "${ARGS[@]}" 2>&1 | tail -12
echo "== decode-only (stream + ckpt, no encoder) =="
"${PY}" -u -m wavear.eval "${ARGS[@]}" --decode-only 2>&1 | tail -8
echo "== files =="
ls -la "${OUT}"
