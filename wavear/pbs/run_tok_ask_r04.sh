#!/bin/bash
# AR ask r04 (a)+(b): decode stability under duplicated frame-0 codes + the
# copy-decode floor.  Deliverable for docs/groups/ar/TOKENIZER_ASK_r04.md
# (due 2026-12-15; r04's gate needs F as its denominator).
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-${EXP}/tokenizer/t3_ask_r04/r01/ask.json}
mkdir -p "$(dirname "${OUT}")"

ARGS=(
  --vae "${VAE}"
  --ckpt "${CKPT}"
  --test-root "${TEST_ROOT:-/gdata1/zhaojy/datasets/test}"
  --clips "${CLIPS:-HoneyBee,Bosphorus,Beauty}"
  --frames "${FRAMES:-17}"
  --temporal-chunk "${TEMPORAL_CHUNK:-2}"
  --out "${OUT}"
)
echo "[ask] ckpt=${CKPT}"
echo "[ask] out=${OUT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
"${PY}" tools/tok_ask_r04.py "${ARGS[@]}"
