#!/bin/bash
# One-cell probe with FULL output (eval_sweep pipes each run through `tail -4`,
# which hides tracebacks).  Used to find out why the T3 baseline produced no dirs.
#   env bash eval_r03_t3_probe.sh
set -u
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
VENV="$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1)"
export PYTHONPATH="${REPO}:${VENV:-}:${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity
KTX="${KTX:-10}"
CLIP="${CLIP:-Beauty}"
OUT="${OUT:-$E/ar/v1_720p_r03/eval_t3_probe/${CLIP}_k${KTX}}"
/opt/conda/bin/python3 -u -m wavear.eval \
  --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
  --ckpt "" \
  --clip "/gdata1/zhaojy/datasets/test/UVG/${CLIP}_1920x1080_120fps_420_8bit_YUV.yuv" \
  --source-fps 120 --fps 16 --source-height 1080 --source-width 1920 \
  --height 720 --width 1280 --frames 17 --k-tx "${KTX}" --i-period 33 \
  --pn 1M --out "${OUT}" \
  --tokenizer-ckpt "$E/tokenizer/t3_v1/r07/ckpt_step20000.pth" \
  --tokenizer-sha256 9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52
