#!/bin/bash
# Gate 0.5 (G121, interactive): 2-rank DDP on the random small trunk.
# Checks: each rank samples its own window, only rank0 writes metrics, and the
# loss curve matches the single-GPU run of the same config.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
VAE_ARGS="${REPO}/wavear/pbs/model_args_vae_only.json"
FRAMES="${FRAMES:-/gdata/public/vimeo_train_33/10000}"
STEPS="${STEPS:-6}"
RUN="${RUN:-/gdata1/zhaojy/exp/ProjectInfinity/$(date +%Y%m%d_%H%M%S)_gate0_ddp}"

mkdir -p "${RUN}"
echo "frames=${FRAMES} steps=${STEPS} nproc=${NPROC:-2} run=${RUN}" | tee "${RUN}/env.txt"

/opt/conda/bin/torchrun --nproc_per_node="${NPROC:-2}" --master_port=29501 \
  -m wavear.train --ddp \
  --random --model-type "${MODEL_TYPE:-infinity_layer12_po2}" \
  --pn 0.06M --frames 3 --window 2 --steps "${STEPS}" --lr "${LR:-1e-3}" \
  --k-tx 2 --fixed-start 0 --train-head \
  --frames-dir "${FRAMES}" \
  --out "${RUN}" \
  --model-args-file "${VAE_ARGS}" 2>&1 | grep -E '"loss"|\[train\]|Error|Traceback|rank' | tee -a "${RUN}/gate0_ddp.log"

echo "--- metrics lines (rank0 only) ---"
wc -l < "${RUN}/metrics.jsonl"
