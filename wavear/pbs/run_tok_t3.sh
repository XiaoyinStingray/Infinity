#!/bin/bash
# T3-v1 temporal-aware fine-tune: W=8 + ctx=2, one A800, 5k steps.
# T3-v1 loss = L1 + temporal L1 (GAN/LeCAM off, DESIGN_REPLY §1);
# LPIPS can be enabled once the package is installed, via PERC=0.1 TEMPORAL_PERC=0.1.
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"

OUT=${OUT:-${EXP}/tok_t3_v1}
mkdir -p "${OUT}"
ARGS=(
  --vae "${VAE}"
  --split "${SPLIT}"
  --out "${OUT}"
  --steps "${STEPS:-5000}"
  --window "${WINDOW:-8}"
  --ctx "${CTX:-2}"
  --lr "${LR:-1e-5}"
  --lr-min "${LR_MIN:-1e-6}"
  --warmup "${WARMUP:-200}"
  --amp "${AMP:-bf16}"
  --rec "${REC:-1.0}"
  --perc "${PERC:-0.0}"
  --temporal-l1 "${TEMPORAL_L1:-0.5}"
  --temporal-perc "${TEMPORAL_PERC:-0.0}"
  --temporal-latent "${TEMPORAL_LATENT:-0.0}"
  --entropy "${ENTROPY:-0.0}"
  --eval-frames "${EVAL_FRAMES:-33}"
  --max-minutes "${MAX_MINUTES:-660}"
  --seed "${SEED:-0}"
)
if [ -n "${RESUME:-}" ]; then
  ARGS+=(--resume "${RESUME}")
fi
python tools/tok_t3_train.py "${ARGS[@]}"
