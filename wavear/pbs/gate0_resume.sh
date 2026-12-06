#!/bin/bash
# Gate 0 (AGENTS §7.1): save -> resume round trip on the new parameters only.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
VAE_ARGS="${REPO}/wavear/pbs/model_args_vae_only.json"
FRAMES="${FRAMES:-/gdata/public/vimeo_train_33/10000}"
CKPT="${CKPT:?set CKPT to the new_params.pt from gate0_small.sh}"
RUN="${RUN:-/gdata1/zhaojy/exp/ProjectInfinity/$(date +%Y%m%d_%H%M%S)_gate0_resume}"

mkdir -p "${RUN}"
"${PY}" -u -m wavear.train \
  --random --model-type "${MODEL_TYPE:-infinity_layer12_po2}" \
  --pn 0.06M --frames 3 --window 2 --fixed-start 0 \
  --steps 1 --k-tx 2 --resume "${CKPT}" \
  --frames-dir "${FRAMES}" \
  --out "${RUN}" \
  --model-args-file "${VAE_ARGS}" 2>&1 | grep -E "resumed|missing|loss|Error|Traceback" | tee -a "${RUN}/gate0_resume.log"
