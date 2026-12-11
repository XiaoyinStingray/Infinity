#!/bin/bash
# T4 eval launcher (bits-only).  MODE=g0|g2|g3|test; each writes one json.
# G0 must run on the *init* ckpt (k_tx=13 has no suffix and must equal T3-20k).
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODE=${MODE:-g2}
CKPT=${CKPT:-${EXP}/tokenizer/t4_v1/r01/ckpt_step10000.pth}
TOKENIZER_T3=${TOKENIZER_T3:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
AR_CKPT=${AR_CKPT:-${EXP}/ar/v1_720p_r03/r01/ckpt_step1000.pth}
MODEL_ARGS=${MODEL_ARGS:-${REPO}/wavear/pbs/model_args_2b.json}
K_TX=${K_TX:-4,6,8,10,13}
OUT=${OUT:-${EXP}/tokenizer/t4_v1_eval/${MODE}.json}
mkdir -p "$(dirname "${OUT}")"

ARGS=(
  --mode "${MODE}"
  --vae "${VAE}"
  --ckpt "${CKPT}"
  --t3-ckpt "${TOKENIZER_T3}"
  --model-args "${MODEL_ARGS}"
  --ar-ckpt "${AR_CKPT}"
  --split "${SPLIT}"
  --clips "${CLIPS:-8}"
  --frames "${EVAL_FRAMES:-8}"
  --k-tx "${K_TX}"
  --i-period "${I_PERIOD:-33}"
  --temporal-chunk "${TEMPORAL_CHUNK:-2}"
  --test-root "${TEST_ROOT:-/gdata1/zhaojy/datasets/test}"
  --sets "${SETS:-HEVC-B,UVG}"
  --out "${OUT}"
)
[ "${AR_RANDOM:-0}" = "1" ] && ARGS+=(--ar-random)

echo "[t4-eval] mode=${MODE} ckpt=${CKPT} k_tx=${K_TX} clips=${CLIPS:-8}"
echo "[t4-eval] out=${OUT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

"${PY}" tools/tok_t4_eval.py "${ARGS[@]}"
