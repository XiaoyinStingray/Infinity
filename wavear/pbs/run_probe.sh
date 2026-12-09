#!/bin/bash
# Formal-run launcher (720p, 2B, adapters+gates only).
# Called by train_probe_*.pbs; interactive gates use the gate0_* scripts instead.
set -euo pipefail

REPO=/ghome/zhaojy/tasks/Infinity
EXP=/gdata1/zhaojy/exp/ProjectInfinity
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
cd "${REPO}"

CAMPAIGN="${CAMPAIGN:-v1_720p_probe}"
RUN="${RUN:-r01}"
RUN_DIR="${EXP}/ar/${CAMPAIGN}/${RUN}"
mkdir -p "${RUN_DIR}"

PY=/opt/conda/bin/python
NPROC="${NPROC:-1}"
PN="${PN:-1M}"
FRAMES="${FRAMES:-33}"
WINDOW="${WINDOW:-8}"
STEPS="${STEPS:-1000}"
K_TX="${K_TX:-0,2,4,6}"
GEOMETRY="${GEOMETRY:-ben}"
LR="${LR:-1e-4}"
MAX_MINUTES="${MAX_MINUTES:-1380}"
VAL_EVERY="${VAL_EVERY:-0}"
VAL_CLIPS="${VAL_CLIPS:-0}"
WARMUP="${WARMUP:-0}"
TX_WEIGHT="${TX_WEIGHT:-1.0}"
K_TX_STAGES="${K_TX_STAGES:-}"
SPLIT_FILE="${SPLIT_FILE:-${EXP}/progvc720_split.json}"
DATASET_ROOT="${DATASET_ROOT:-/gdata1/zhaojy/datasets/progvc720}"
FFMPEG="${FFMPEG:-/gdata1/zhaojy/tools/ffmpeg/ffmpeg}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-${REPO}/wavear/pbs/model_args_2b.json}"
RESUME="${RESUME:-}"

{
  echo "campaign=${CAMPAIGN} run=${RUN}"
  echo "pn=${PN} frames=${FRAMES} window=${WINDOW} steps=${STEPS} k_tx=${K_TX}"
  echo "lr=${LR} max_minutes=${MAX_MINUTES} nproc=${NPROC} val_every=${VAL_EVERY}/${VAL_CLIPS} (ckpt: steps/4, /2, all)"
  echo "split=${SPLIT_FILE} root=${DATASET_ROOT}"
  echo "host=$(hostname)"; date
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
} | tee "${RUN_DIR}/env.txt"

# Never touch more than the scheduler gave us: assert the visible GPU count.
# (Nothing here sets CUDA_VISIBLE_DEVICES; that is injected by PBS.)
if [ "${NPROC}" -eq 1 ]; then
  /opt/conda/bin/python - <<'PY'
import torch
n = torch.cuda.device_count()
print(f"[run_probe] visible gpus = {n}")
assert n == 1, f"expected exactly 1 visible GPU, got {n} -- refusing to run"
PY
fi

COMMON=(
  --split-file "${SPLIT_FILE}"
  --dataset-root "${DATASET_ROOT}"
  --ffmpeg "${FFMPEG}"
  --pn "${PN}"
  --frames "${FRAMES}"
  --window "${WINDOW}"
  --steps "${STEPS}"
  --lr "${LR}"
  --k-tx "${K_TX}"
  --geometry "${GEOMETRY}"
  --checkpoint-blocks
  --per-frame
  --max-minutes "${MAX_MINUTES}"
  --val-every "${VAL_EVERY}"
  --val-clips "${VAL_CLIPS}"
  --warmup "${WARMUP}"
  --tx-weight "${TX_WEIGHT}"
  --out "${RUN_DIR}"
  --model-args-file "${MODEL_ARGS_FILE}"
)
[ -n "${K_TX_STAGES}" ] && COMMON+=(--k-tx-stages "${K_TX_STAGES}")
[ -n "${RESUME}" ] && COMMON+=(--resume "${RESUME}")

if [ "${NPROC}" -gt 1 ]; then
  /opt/conda/bin/torchrun --nproc_per_node="${NPROC}" --master_port=29500 \
    -m wavear.train --ddp "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
else
  "${PY}" -u -m wavear.train "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
fi
echo "done: ${RUN_DIR}"
