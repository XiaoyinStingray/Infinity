#!/bin/bash
# Adjacent-frame code similarity (T3.5 motivation).  Encode only: no decode, no
# LPIPS, deterministic -- answers "how many P frames are static in code space".
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-${EXP}/tokenizer/t3_static_stats/r01/stats.json}
mkdir -p "$(dirname "${OUT}")"

echo "[stats] ckpt=${CKPT} frames=${FRAMES:-17} sets=${SETS:-UVG,HEVC-B} val=${VAL_CLIPS:-8}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
"${PY}" tools/tok_static_stats.py \
  --vae "${VAE}" \
  --ckpt "${CKPT}" \
  --split "${SPLIT}" \
  --test-root "${TEST_ROOT:-/gdata1/zhaojy/datasets/test}" \
  --sets "${SETS:-UVG,HEVC-B}" \
  --val-clips "${VAL_CLIPS:-8}" \
  --frames "${FRAMES:-17}" \
  --out "${OUT}"
