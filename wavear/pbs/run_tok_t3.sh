#!/bin/bash
# T3-v1 temporal-aware fine-tune: W=8 + ctx=2, one A800, 5k steps.
# T3-v1 loss = L1 + LPIPS + temporal (GAN/LeCAM off, DESIGN_REPLY §1).
# A formal run requires TEST_LIST (UVG / HEVC-B) for the no-overlap check and
# the `lpips` package; set FORMAL=0 only for a smoke that will not be reported.
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
# CUDA allocator fragmentation caused a 10k-step OOM with 16 GiB reserved
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

FORMAL=${FORMAL:-1}
OUT=${OUT:-${EXP}/tokenizer/t3_v1/r01}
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
  --temporal-chunk "${TEMPORAL_CHUNK:-2}"
  --rec "${REC:-1.0}"
  --perc "${PERC:-0.1}"
  --temporal-l1 "${TEMPORAL_L1:-0.5}"
  --temporal-perc "${TEMPORAL_PERC:-0.1}"
  --temporal-latent "${TEMPORAL_LATENT:-0.0}"
  --entropy "${ENTROPY:-0.0}"
  --dists-loss "${DISTS_LOSS:-0.0}"
  --eval-frames "${EVAL_FRAMES:-8}"
  --val-every "${VAL_EVERY:-250}"
  --max-minutes "${MAX_MINUTES:-660}"
  --seed "${SEED:-0}"
)
if [ "${FORMAL}" = "1" ]; then
  if [ -z "${TEST_LIST:-}" ]; then
    echo "[tok] formal run needs TEST_LIST (UVG / HEVC-B); set FORMAL=0 for a smoke" >&2
    exit 2
  fi
  ARGS+=(--formal --test-list "${TEST_LIST}")
fi
if [ -n "${RESUME:-}" ]; then
  ARGS+=(--resume "${RESUME}")
fi
if [ "${RESUME_MODEL_ONLY:-0}" = "1" ]; then
  ARGS+=(--resume-model-only)
fi
"${PY}" tools/tok_t3_train.py "${ARGS[@]}"
