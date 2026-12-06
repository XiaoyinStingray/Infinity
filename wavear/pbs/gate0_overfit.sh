#!/bin/bash
# Gate 0 (AGENTS §7.1): single-batch overfit, loss MUST go down.
# Trainable everything (--no-freeze-trunk) so this proves gradients flow through
# the whole chain; it is a code check, not a mechanism claim.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
VAE_ARGS="${REPO}/wavear/pbs/model_args_vae_only.json"
FRAMES="${FRAMES:-/gdata/public/vimeo_train_33/10000}"
STEPS="${STEPS:-40}"
RUN="${RUN:-/gdata1/zhaojy/exp/ProjectInfinity/$(date +%Y%m%d_%H%M%S)_gate0_overfit}"

mkdir -p "${RUN}"
echo "frames=${FRAMES} steps=${STEPS} run=${RUN}" | tee "${RUN}/env.txt"

"${PY}" -u -m wavear.train \
  --random --model-type "${MODEL_TYPE:-infinity_layer12_po2}" \
  --pn 0.06M --frames 3 --window 2 --fixed-start 0 \
  --steps "${STEPS}" --lr "${LR:-1e-3}" --k-tx 2 \
  --no-freeze-trunk \
  --frames-dir "${FRAMES}" \
  --out "${RUN}" \
  --model-args-file "${VAE_ARGS}" 2>&1 | grep -E '"loss"|\[train\]|Error|Traceback' | tee -a "${RUN}/gate0_overfit.log"
