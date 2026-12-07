#!/bin/bash
# T0 + T3-smoke on the debug node (interactive, NOT a PBS job; AGENTS §7.1).
# From gwork:
#   ssh G121 bash /ghome/zhaojy/tools/on_g121.sh \
#     'bash /ghome/zhaojy/tasks/Infinity/wavear/pbs/run_tok_smoke.sh'
# The start script injects CUDA_VISIBLE_DEVICES (0,1); never set it here.
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"

RUN=${RUN:-${EXP}/tokenizer/_debug/t0_t3_$(date +%Y%m%d_%H%M%S)}
mkdir -p "${RUN}"

# first val clip as the smoke input (frozen split, already exists)
CLIP=${CLIP:-$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["val"][0])' "$SPLIT")}

echo "[tok] T0"
"${PY}" tools/tok_t0_check.py --vae "${VAE}" --clip "${CLIP}" --frames 3 \
  --out "${RUN}/t0.json"

echo "[tok] data check (overlap not checked unless TEST_LIST is set)"
DATA_ARGS=(--split "${SPLIT}" --probe 4 --out "${RUN}/data.json")
if [ -n "${TEST_LIST:-}" ]; then
  DATA_ARGS+=(--test-list "${TEST_LIST}")
fi
"${PY}" tools/tok_data_check.py "${DATA_ARGS[@]}" || true

echo "[tok] T3 smoke (T=1, I reset, causal, memory, 1 step)"
"${PY}" tools/tok_t3_smoke.py --vae "${VAE}" --clip "${CLIP}" \
  --frames 1,8,33 --step-frames 8 --out "${RUN}/t3_smoke.json"

echo "[tok] done: ${RUN}"
