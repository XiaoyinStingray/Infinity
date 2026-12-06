#!/bin/bash
# Formal-run launcher for the v2 temporal AR probe.
#
# Interactive gates (AGENTS §7.1) do NOT use this file and do NOT use qsub:
#   Gate 0  python -m wavear.train --random --model-type infinity_layer12 \
#             --pn 0.06M --steps 1 --frames-dir <toy> --out exp/<run_id>
#   Gate 1  same as above without --random, 1 batch
#
# This script only wraps the *formal* run; the PBS file calls it with `bash`.
set -euo pipefail

REPO=/ghome/zhaojy/tasks/ProjectInfinity
EXP=/gdata1/zhaojy/exp/ProjectInfinity
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
cd "${REPO}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_ar_probe}"
RUN_DIR="${EXP}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

PY=/opt/conda/bin/python
NPROC="${NPROC:-1}"
FRAMES_DIR="${FRAMES_DIR:?set FRAMES_DIR to the clip folder (im000.png ...)}"
PN="${PN:-1M}"
WINDOW="${WINDOW:-9}"
STEPS="${STEPS:-300}"
K_TX="${K_TX:-2,4,6}"
GEOMETRY="${GEOMETRY:-ben}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-${REPO}/wavear/pbs/model_args_2b.json}"

{
  echo "run_id=${RUN_ID}"
  echo "frames_dir=${FRAMES_DIR}"
  echo "pn=${PN} window=${WINDOW} steps=${STEPS} k_tx=${K_TX} geometry=${GEOMETRY}"
  echo "nproc=${NPROC}"
  echo "host=$(hostname)"
  date
} | tee "${RUN_DIR}/env.txt"

COMMON=(
  --frames-dir "${FRAMES_DIR}"
  --pn "${PN}"
  --window "${WINDOW}"
  --steps "${STEPS}"
  --k-tx "${K_TX}"
  --geometry "${GEOMETRY}"
  --out "${RUN_DIR}"
  --model-args "$(cat "${MODEL_ARGS_FILE}")"
  --save "${RUN_DIR}/new_params.pt"
)

if [ "${NPROC}" -gt 1 ]; then
  /opt/conda/bin/torchrun --nproc_per_node="${NPROC}" --master_port=29500 \
    -m wavear.train --ddp "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
else
  "${PY}" -u -m wavear.train "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
fi

echo "done: ${RUN_DIR}"
