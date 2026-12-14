#!/bin/bash
# T3.5 decoder-only repair: 1x A800, past temporal slices only (PLAN_T35 §4).
#
#   CHUNK_CHECK=1 bash ...            # H1 pre-flight only (2 min), then exit
#   STEPS=500 bash ...                # formal repair
#   STEPS=500 RESUME=.../ckpt_step250.pth bash ...
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-${EXP}/tokenizer/t3v5_repair/r01}
mkdir -p "${OUT}"

ARGS=(
  --vae "${VAE}"
  --ckpt "${CKPT}"   --teacher-ckpt "${TEACHER_CKPT:-${CKPT}}"
  --split "${SPLIT}"
  --out "${OUT}"
  --steps "${STEPS:-500}"
  --window "${WINDOW:-4}"
  --lr "${LR:-1.5e-5}"
  --warmup "${WARMUP:-50}"
  --amp "${AMP:-bf16}"
  --temporal-chunk "${TEMPORAL_CHUNK:-2}"
  --w-real "${W_REAL:-0.5}"
  --w-static "${W_STATIC:-0.25}"
  --w-prev "${W_PREV:-0.25}"
  --lambda-teacher "${LAMBDA_TEACHER:-0.75}"
  --lambda-static "${LAMBDA_STATIC:-1.0}"
  --lambda-prev "${LAMBDA_PREV:-0.5}"
  --perc "${PERC:-0.1}"
  --gate-every "${GATE_EVERY:-250}"
  --gate-clips "${GATE_CLIPS:-3}"
  --max-minutes "${MAX_MINUTES:-460}"
  --seed "${SEED:-0}"
)
[ -n "${RESUME:-}" ] && ARGS+=(--resume "${RESUME}")
[ -n "${MILESTONES:-}" ] && ARGS+=(--milestones "${MILESTONES}")
[ "${DRY_RUN:-0}" = "1" ] && ARGS+=(--dry-run)

echo "[t35] ckpt=${CKPT} out=${OUT} steps=${STEPS:-500} window=${WINDOW:-4} chunk_check=${CHUNK_CHECK:-0}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# H1 pre-flight (PLAN_T35 §3): decoding must not depend on the conv chunking.
# Runs first inside the same job so a chunk/padding bug cannot be trained into
# the weights; a failure here does not abort the repair, it is reported.
if [ "${CHUNK_CHECK:-0}" = "1" ]; then
  echo "[t35] chunk pre-flight (chunk=2 vs one-shot)"
  "${PY}" tools/tok_t35_repair.py     --vae "${VAE}" --ckpt "${CKPT}" --split "${SPLIT}"     --out "${OUT}/chunk_check.json" --chunk-check     || echo "[t35] chunk pre-flight FAILED"
fi

"${PY}" tools/tok_t35_repair.py "${ARGS[@]}"

# Optional: full gate on the last saved milestone right after training, so a
# short continuation needs one queue slot instead of two.
if [ "${GATES_AFTER:-0}" = "1" ]; then
  LAST=$(ls -1 "${OUT}"/ckpt_step*.pth 2>/dev/null | sort -V | tail -1)
  if [ -n "${LAST}" ]; then
    TAG=$(basename "${LAST}" .pth)
    echo "[t35] gates on ${LAST}"
    CKPT="${LAST}" OUT="${OUT}/gates_${TAG}" COUNT="${COUNT:-8}"       bash "$(dirname "$0")/run_tok_t35_gates.sh" || echo "[t35] gates FAILED"
  else
    echo "[t35] no checkpoint to gate"
  fi
fi
