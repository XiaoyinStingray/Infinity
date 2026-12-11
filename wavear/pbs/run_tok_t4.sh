#!/bin/bash
# T4-v1 MRTC fine-tune: encoder + quantizer trainable, 3D decoder and AR v0 frozen.
# PLAN_MRTC §2/§5: one P frame per step, ctx=3 (W=4), λ_k = C λ* / N_t(k_tx).
#
# G0/G1 smoke (no rate term, 3 steps):
#   STEPS=3 LAMBDA_STAR=0 FORMAL=0 OUT=.../tokenizer/_debug/t4_smoke bash run_tok_t4.sh
# λ probe (per candidate λ*, 500 steps, no checkpoints):
#   STEPS=500 LAMBDA_STAR=0.3 LAMBDA_PROBE=1 OUT=.../tokenizer/t4_v1/probe_l03 bash run_tok_t4.sh
# Formal:
#   STEPS=10000 LAMBDA_STAR=<selected> LAMBDA_PROBE=0 OUT=.../tokenizer/t4_v1/r01 bash run_tok_t4.sh
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

FORMAL=${FORMAL:-1}
TOKENIZER_CKPT=${TOKENIZER_CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
AR_CKPT=${AR_CKPT:-${EXP}/ar/v1_720p_r03/r01/ckpt_step1000.pth}
MODEL_ARGS=${MODEL_ARGS:-${REPO}/wavear/pbs/model_args_2b.json}
OUT=${OUT:-${EXP}/tokenizer/t4_v1/r01}
mkdir -p "${OUT}"

ARGS=(
  --vae "${VAE}"
  --tokenizer-ckpt "${TOKENIZER_CKPT}"
  --model-args "${MODEL_ARGS}"
  --ar-ckpt "${AR_CKPT}"
  --split "${SPLIT}"
  --out "${OUT}"
  --steps "${STEPS:-10000}"
  --ctx "${CTX:-3}"
  --lr "${LR:-1e-5}"
  --lr-min "${LR_MIN:-1e-6}"
  --warmup "${WARMUP:-200}"
  --amp "${AMP:-bf16}"
  --temporal-chunk "${TEMPORAL_CHUNK:-2}"
  --l1 "${L1:-1.0}"
  --perc "${PERC:-0.1}"
  --temporal-l1 "${TEMPORAL_L1:-0.25}"
  --temporal-perc "${TEMPORAL_PERC:-0.05}"
  --temporal-latent "${TEMPORAL_LATENT:-0.0}"
  --temporal-pairs "${TEMPORAL_PAIRS:-target}"
  --c "${C:-1.0}"
  --lambda-star "${LAMBDA_STAR:-0.0}"
  --i-period "${I_PERIOD:-33}"
  --eval-frames "${EVAL_FRAMES:-8}"
  --val-every "${VAL_EVERY:-500}"
  --val-clips "${VAL_CLIPS:-8}"
  --val-k-tx "${VAL_K_TX:-8}"
  --max-minutes "${MAX_MINUTES:-7000}"
  --seed "${SEED:-0}"
)
[ "${AR_RANDOM_INIT:-0}" = "1" ] && ARGS+=(--ar-random)
[ "${AR_BASE_ONLY:-0}" = "1" ] && ARGS+=(--ar-base-only)
[ -n "${MODEL_TYPE:-}" ] && ARGS+=(--model-type "${MODEL_TYPE}")
[ -n "${PN:-}" ] && ARGS+=(--pn "${PN}")
if [ "${FORMAL}" = "1" ]; then
  if [ -z "${TEST_LIST:-}" ]; then
    echo "[t4] formal run needs TEST_LIST (UVG / HEVC-B); set FORMAL=0 for a smoke" >&2
    exit 2
  fi
  ARGS+=(--formal --test-list "${TEST_LIST}")
fi
if [ -n "${RESUME:-}" ]; then
  ARGS+=(--resume "${RESUME}")
fi
[ "${RESUME_MODEL_ONLY:-0}" = "1" ] && ARGS+=(--resume-model-only)
[ "${LAMBDA_PROBE:-0}" = "1" ] && ARGS+=(--lambda-probe)
[ "${NO_CHECKPOINTS:-0}" = "1" ] && ARGS+=(--no-checkpoints)
[ "${GRAD_RATIO:-0}" = "1" ] && ARGS+=(--grad-ratio)
[ "${DRY_RUN:-0}" = "1" ] && ARGS+=(--dry-run)

echo "[t4] out=${OUT} steps=${STEPS:-10000} lambda_star=${LAMBDA_STAR:-0.0} ctx=${CTX:-3}"
echo "[t4] tokenizer=${TOKENIZER_CKPT}"
echo "[t4] ar=${AR_CKPT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

"${PY}" tools/tok_t4_train.py "${ARGS[@]}"
