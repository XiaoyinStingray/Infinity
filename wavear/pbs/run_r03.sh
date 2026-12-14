#!/bin/bash
# r03 launcher: AR v0 on the frozen T3-20k package (docs/groups/ar/PLAN_r03.md).
#
# Everything is env-overridable so the same script runs the Gate-0 preflight and
# the formal job.  Defaults are the plan's §3 recipe.
#
#   env STEPS=3 PN=0.25M SMALL_MODEL=1 VERIFY_I_FRAME=1 VAL_CLIPS=1 bash run_r03.sh
#
# NOTE: do not call this knob RANDOM -- bash's $RANDOM builtin silently wins and
# would make every formal run a random small model (that is exactly what the
# first Gate-1 did).
#
set -euo pipefail

REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
# the venv only adds extras (lpips for the val pixel check); it has no torch, so
# prepending cannot shadow the container's torch
VENV_SITE="$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1)"
export PYTHONPATH="${REPO}:${VENV_SITE:-}:${PYTHONPATH:-}"
# the 33-frame 720p encode allocates big chunks; fragmentation was part of
# the Gate-1 OOM (torch suggested this flag in the traceback)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# T=17 / 720p: the 3D VAE's group_norm wants one 7.47 GiB buffer per encode and the
# upsample ~4 GiB.  Chunking T is exact to 3e-6 and is what makes training survive
# a shared card (r05 hit "73% of the card + a co-tenant" and OOMed at step 0).
export WAVEAR_GROUPNORM_CHUNK="${WAVEAR_GROUPNORM_CHUNK:-1}"
export WAVEAR_UPSAMPLE_CHUNK="${WAVEAR_UPSAMPLE_CHUNK:-1}"
MEM_DEBUG="${MEM_DEBUG:-1}"
[ "${MEM_DEBUG}" != "0" ] && export WAVEAR_MEM_DEBUG=1
cd "${REPO}"

CAMPAIGN="${CAMPAIGN:-v1_720p_r03}"
RUN="${RUN:-r01}"
RUN_DIR="${EXP}/ar/${CAMPAIGN}/${RUN}"
mkdir -p "${RUN_DIR}"

PY="${PY:-/opt/conda/bin/python}"
NPROC="${NPROC:-4}"
PN="${PN:-1M}"
FRAMES="${FRAMES:-33}"
WINDOW="${WINDOW:-8}"
STEPS="${STEPS:-1000}"
MAX_MINUTES="${MAX_MINUTES:-5400}"
START_STEP="${START_STEP:-}"
MILESTONES="${MILESTONES:-}"

# ---- capacity (PLAN §2.1-§2.4) -------------------------------------------
ADAPTER_EVERY="${ADAPTER_EVERY:-1}"
ADAPTER_LAYERS="${ADAPTER_LAYERS:-}"
OFFLOAD_SAVED="${OFFLOAD_SAVED:-1}"
EMPTY_CACHE="${EMPTY_CACHE:-1}"
CKPT_MODE="${CKPT_MODE:-frames}"   # frames | blocks
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
INPUT_ADAPTER="${INPUT_ADAPTER:-1}"
P_HEAD="${P_HEAD:-1}"

# ---- optimizer (PLAN §3: layered lr, warmup 100, cosine) ------------------
LR="${LR:-5e-4}"              # adapters / gates / roles / embeddings
LR_INPUT="${LR_INPUT:-1e-3}"  # input adapter + P head copy
LR_LORA="${LR_LORA:-2e-4}"
WARMUP="${WARMUP:-100}"

# ---- loss (PLAN §4) ------------------------------------------------------
TX_WEIGHT="${TX_WEIGHT:-1.0}"
SUFFIX_WEIGHT="${SUFFIX_WEIGHT:-0.25}"
LAMBDA_REC="${LAMBDA_REC:-0.5}"
LAMBDA_TEMPORAL="${LAMBDA_TEMPORAL:-0.025}"
LAMBDA_RAMP="${LAMBDA_RAMP:-100}"
LAMBDA_CALIBRATE="${LAMBDA_CALIBRATE:-1}"
K_TX="${K_TX:-10}"
K_TX_STAGES="${K_TX_STAGES:-0.2:12,10,8 0.6:10,8,6 1.0:10,8,6,4}"

# ---- validation / sampling ----------------------------------------------
VAL_EVERY="${VAL_EVERY:-250}"
VAL_CLIPS="${VAL_CLIPS:-32}"
VAL_K_TX="${VAL_K_TX:-8}"
VAL_DECODE_CLIPS="${VAL_DECODE_CLIPS:-2}"
NO_REPLACE="${NO_REPLACE:-1}"

# ---- tokenizer pin (docs/groups/tokenizer/DELIVERABLE.md) ----------------
# an explicit empty value must stay empty (Gate 0 runs the stock 2D VAE)
TOKENIZER_CKPT="${TOKENIZER_CKPT-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOKENIZER_SHA="${TOKENIZER_SHA:-}"     # fill once the deliverable pins it
TEMPORAL_CHUNK="${TEMPORAL_CHUNK:-2}"

# ---- data ---------------------------------------------------------------
SPLIT_FILE="${SPLIT_FILE:-${EXP}/progvc720_split.json}"
DATASET_ROOT="${DATASET_ROOT:-/gdata1/zhaojy/datasets/progvc720}"
FFMPEG="${FFMPEG:-/gdata1/zhaojy/tools/ffmpeg/ffmpeg}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-${REPO}/wavear/pbs/model_args_2b.json}"
GEOMETRY="${GEOMETRY:-ben}"
SMALL_MODEL="${SMALL_MODEL:-0}"
MODEL_TYPE="${MODEL_TYPE:-infinity_layer12_po2}"
RESUME="${RESUME:-}"
WARM_START="${WARM_START:-}"
VERIFY_I_FRAME="${VERIFY_I_FRAME:-0}"

# ---- r04 differential reference (PLAN_r04 §3) -----------------------------
RESIDUAL_INPUT="${RESIDUAL_INPUT:-0}"
PER_TOKEN_GATE="${PER_TOKEN_GATE:-0}"
RESIDUAL_BITS="${RESIDUAL_BITS:-0}"
STATIC_WIN="${STATIC_WIN:-0}"
P_BIAS_INIT="${P_BIAS_INIT:-8}"
ENTROPY_AC="${ENTROPY_AC:-0}"
REF_JITTER="${REF_JITTER:-0}"
LR_RESID="${LR_RESID:-0}"

{
  echo "campaign=${CAMPAIGN} run=${RUN}"
  echo "pn=${PN} frames=${FRAMES} window=${WINDOW} steps=${STEPS} start=${START_STEP:-0}"
  echo "adapters_every=${ADAPTER_EVERY} layers=${ADAPTER_LAYERS:-auto} offload=${OFFLOAD_SAVED} ckpt=${CKPT_MODE} lora=${LORA_RANK}/${LORA_ALPHA} input=${INPUT_ADAPTER} p_head=${P_HEAD}"
  echo "lr=${LR} lr_input=${LR_INPUT} lr_lora=${LR_LORA} warmup=${WARMUP}"
  echo "tx=${TX_WEIGHT} suffix=${SUFFIX_WEIGHT} lam_rec=${LAMBDA_REC} lam_t=${LAMBDA_TEMPORAL} ramp=${LAMBDA_RAMP} calib=${LAMBDA_CALIBRATE}"
  echo "k_tx=${K_TX} stages=${K_TX_STAGES}"
  echo "val=${VAL_EVERY}/${VAL_CLIPS} k_tx=${VAL_K_TX} decode=${VAL_DECODE_CLIPS} no_replace=${NO_REPLACE}"
  echo "tokenizer=${TOKENIZER_CKPT} chunk=${TEMPORAL_CHUNK} sha=${TOKENIZER_SHA:-unpinned}"
  echo "vae chunks: groupnorm=${WAVEAR_GROUPNORM_CHUNK} upsample=${WAVEAR_UPSAMPLE_CHUNK}"
  echo "r05: residual_bits=${RESIDUAL_BITS} static_win=${STATIC_WIN} p_bias_init=${P_BIAS_INIT} ac=${ENTROPY_AC}"
  echo "r04/r05: warm_start=${WARM_START:-none} resid_input=${RESIDUAL_INPUT} streams=${RESID_STREAMS} gate=${PER_TOKEN_GATE} jitter=${REF_JITTER} lr_resid=${LR_RESID}"
  echo "small_model=${SMALL_MODEL} model_args=${MODEL_ARGS_FILE}"
echo "split=${SPLIT_FILE} root=${DATASET_ROOT}"
  echo "host=$(hostname)"; date
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
} | tee "${RUN_DIR}/env.txt"

if [ "${NPROC}" -eq 1 ]; then
  "${PY}" - <<'PY'
import torch
n = torch.cuda.device_count()
print(f"[run_r03] visible gpus = {n}")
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
  --lr-input "${LR_INPUT}"
  --lr-lora "${LR_LORA}"
  --warmup "${WARMUP}"
  --tx-weight "${TX_WEIGHT}"
  --suffix-weight "${SUFFIX_WEIGHT}"
  --lambda-rec "${LAMBDA_REC}"
  --lambda-temporal "${LAMBDA_TEMPORAL}"
  --lambda-ramp "${LAMBDA_RAMP}"
  --k-tx "${K_TX}"
  --geometry "${GEOMETRY}"
  --adapter-every "${ADAPTER_EVERY}"
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --temporal-chunk "${TEMPORAL_CHUNK}"
  --val-every "${VAL_EVERY}"
  --val-clips "${VAL_CLIPS}"
  --val-k-tx "${VAL_K_TX}"
  --val-decode-clips "${VAL_DECODE_CLIPS}"
  --max-minutes "${MAX_MINUTES}"
  --out "${RUN_DIR}"
  --model-args-file "${MODEL_ARGS_FILE}"
)

[ "${INPUT_ADAPTER}" != "0" ] && COMMON+=(--input-adapter)
[ "${P_HEAD}" != "0" ] && COMMON+=(--p-head)
[ "${NO_REPLACE}" != "0" ] && COMMON+=(--no-replace)
[ "${VERIFY_I_FRAME}" != "0" ] && COMMON+=(--verify-i-frame)
[ "${LAMBDA_CALIBRATE}" != "0" ] && COMMON+=(--lambda-calibrate)
[ "${SMALL_MODEL}" != "0" ] && COMMON+=(--random --model-type "${MODEL_TYPE}")
[ -n "${ADAPTER_LAYERS}" ] && COMMON+=(--adapter-layers "${ADAPTER_LAYERS}")
[ "${OFFLOAD_SAVED}" != "0" ] && COMMON+=(--offload-saved)
[ "${EMPTY_CACHE}" != "0" ] && COMMON+=(--empty-cache)
[ -n "${K_TX_STAGES}" ] && COMMON+=(--k-tx-stages "${K_TX_STAGES}")
[ -n "${TOKENIZER_CKPT}" ] && COMMON+=(--tokenizer-ckpt "${TOKENIZER_CKPT}")
[ -n "${TOKENIZER_SHA}" ] && COMMON+=(--tokenizer-sha256 "${TOKENIZER_SHA}")
if [ "${CKPT_MODE}" = "blocks" ]; then
  COMMON+=(--checkpoint-blocks)
else
  COMMON+=(--checkpoint-frames)
fi
COMMON+=(--per-frame)
[ -n "${MILESTONES}" ] && COMMON+=(--milestones "${MILESTONES}")
[ -n "${START_STEP}" ] && COMMON+=(--start-step "${START_STEP}")
[ -n "${RESUME}" ] && COMMON+=(--resume "${RESUME}")
[ -n "${WARM_START}" ] && COMMON+=(--warm-start "${WARM_START}")
[ "${RESIDUAL_INPUT}" != "0" ] && COMMON+=(--residual-input)
[ "${PER_TOKEN_GATE}" != "0" ] && COMMON+=(--per-token-gate)
[ "${RESIDUAL_BITS}" != "0" ] && COMMON+=(--residual-bits --static-win "${STATIC_WIN}" --p-bias-init-clips "${P_BIAS_INIT}")
[ "${REF_JITTER}" != "0" ] && COMMON+=(--ref-jitter "${REF_JITTER}")
[ "${LR_RESID}" != "0" ] && COMMON+=(--lr-resid "${LR_RESID}")

if [ "${NPROC}" -gt 1 ]; then
  /opt/conda/bin/torchrun --nproc_per_node="${NPROC}" --master_port=29510 \
    -m wavear.train --ddp "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
else
  "${PY}" -u -m wavear.train "${COMMON[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
fi
echo "done: ${RUN_DIR}"
