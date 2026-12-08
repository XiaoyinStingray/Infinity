#!/bin/bash
# G121 smoke of wavear.eval: one UVG clip, real 2B + milestone ckpt.
# Default pn=1M (720p) because the ckpt was trained on the 13-scale ladder;
# PN=0.25M only works with a ckpt trained at that pn (alpha_s shapes differ).
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
PN="${PN:-1M}"
case "${PN}" in
  1M)   H=720;  W=1280 ;;
  0.25M) H=384; W=688 ;;
  *) echo "unsupported PN=${PN}"; exit 2 ;;
esac
CKPT="${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r01/ckpt_step250.pth}"
OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/eval_smoke_${PN}}"
CLIP="${CLIP:-/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv}"
ARGS=(
  --model-args "${REPO}/wavear/pbs/model_args_2b.json"
  --ckpt "${CKPT}"
  --clip "${CLIP}"
  --source-fps 120 --fps 16 --source-height 1080 --source-width 1920
  --height "${H}" --width "${W}" --frames 17 --k-tx 4 --i-period 33
  --pn "${PN}" --out "${OUT}"
)
echo "== encode+decode (pn=${PN}, ${H}x${W}) =="
"${PY}" -u -m wavear.eval "${ARGS[@]}" 2>&1 | tail -12
echo "== decode-only (stream + ckpt, no encoder) =="
"${PY}" -u -m wavear.eval "${ARGS[@]}" --decode-only 2>&1 | tail -8
echo "== files =="
ls -la "${OUT}"
