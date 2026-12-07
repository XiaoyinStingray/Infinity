#!/bin/bash
# T3-v1 lambda_t sweep: three short runs (control / 0.5x / 1x), W=2, no checkpoints.
# One dedicated 24 GB GPU (4090D 1:s).  Output: exp/tokenizer/t3_lambda_sweep_v1/r01..r03
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
CAMPAIGN=${CAMPAIGN:-t3_lambda_sweep_v1}
STEPS=${STEPS:-200}
WINDOW=${WINDOW:-2}
CTX=${CTX:-0}
MAX_MINUTES=${MAX_MINUTES:-45}

run_one() {
  local scale="$1" run="$2"
  local tl tp out
  tl=$("${PY}" -c "print(0.5 * ${scale})")
  tp=$("${PY}" -c "print(0.1 * ${scale})")
  out="${EXP}/tokenizer/${CAMPAIGN}/${run}"
  mkdir -p "${out}"
  echo "[sweep] scale=${scale} tl=${tl} tp=${tp} -> ${out}"
  "${PY}" tools/tok_t3_train.py \
    --vae "${VAE}" --split "${SPLIT}" --out "${out}" \
    --device cuda --steps "${STEPS}" --window "${WINDOW}" --ctx "${CTX}" \
    --amp bf16 --rec 1.0 --perc 0.1 \
    --temporal-l1 "${tl}" --temporal-perc "${tp}" \
    --eval-frames "${EVAL_FRAMES:-2}" --val-every 0 --val-clips 8 \
    --no-checkpoints --max-minutes "${MAX_MINUTES}" > "${out}/run.log" 2>&1
  echo "[sweep] ${run} exit=$? $(tail -1 "${out}/run.log" 2>/dev/null)"
}

run_one 0    r01
run_one 0.5  r02
run_one 1.0  r03
