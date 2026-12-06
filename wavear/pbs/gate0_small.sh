#!/bin/bash
# Gate 0 (AGENTS §7.1): random 125M trunk + real VAE + a real clip, 1 step.
# Interactive only, on G121, in a separate container (on_g121_ar.sh).
set -u
set -o pipefail
export WAVEAR_DEBUG=${WAVEAR_DEBUG:-1}
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
VAE_ARGS="${REPO}/wavear/pbs/model_args_vae_only.json"
FRAMES="${FRAMES:-/gdata/public/vimeo_train_33/10000}"
NF="${NF:-3}"
RUN="${RUN:-/gdata1/zhaojy/exp/ProjectInfinity/$(date +%Y%m%d_%H%M%S)_gate0}"

mkdir -p "${RUN}"
{
  echo "frames=${FRAMES} n_frames=${NF} run=${RUN}"
  echo "host=$(hostname)" ; date
} | tee "${RUN}/env.txt"

"${PY}" -u -m wavear.train \
  --random --model-type ${MODEL_TYPE:-infinity_layer12_po2} \
  --pn 0.06M --frames "${NF}" --window 2 --steps 1 --k-tx 0,2 \
  --frames-dir "${FRAMES}" \
  --out "${RUN}" \
  --model-args "$(cat "${VAE_ARGS}")" \
  --save "${RUN}/new_params.pt" 2>&1 | tee -a "${RUN}/gate0.log"

echo "exit=$? log=${RUN}/gate0.log"
