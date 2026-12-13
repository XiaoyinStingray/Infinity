#!/bin/bash
# One-point diagnostic for "the eval dies silently in the first forward".
#
# Two points, in this order, so the failure is attributable:
#   (a) r03 ckpt250   -- flags off, i.e. the proven path.  If THIS dies, the
#       environment changed (host RAM on the node), not r04.
#   (b) the calibrated r04 ckpt -- M1 + M2 on.
#
# Diagnostics are on: CUDA_LAUNCH_BLOCKING (a bad kernel reports where it
# happened instead of at the next sync), faulthandler (a SIGSEGV prints a Python
# stack), TORCH_SHOW_CPP_STACKTRACES, and WAVEAR_MEM_DEBUG (GPU peak per frame).
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
UVG="${UVG:-/gdata1/zhaojy/datasets/test/UVG}"
PY="${PY:-/opt/conda/bin/python}"
OUT="${OUT:-$EXP/ar/v1_720p_dbg}"
TOK="${TOK:-$EXP/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
R03_CKPT="${R03_CKPT:-$EXP/ar/v1_720p_r03/r01/ckpt_step250.pth}"
PRIOR_CKPT="${PRIOR_CKPT:-$EXP/ar/v1_720p_r04_s/prior0/ckpt_prior.pth}"
CLIP="${CLIP:-$UVG/HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv}"
KTX="${KTX:-8}"

VENV_SITE="$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1)"
export PYTHONPATH="${REPO}:${VENV_SITE:-}:${PYTHONPATH:-}"
export CUDA_LAUNCH_BLOCKING=1
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export WAVEAR_MEM_DEBUG=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cpu
export WAVEAR_FREE_MODEL_BEFORE_DECODE=1
export WAVEAR_TOKENIZER_DTYPE=bf16
cd "${REPO}" || exit 1

echo "[dbg] host=$(hostname)"; date; free -g | head -3; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

one () {  # $1 = tag, $2 = ckpt
  local tag="$1" ckpt="$2" d="${OUT}/${tag}_k${KTX}"
  mkdir -p "${d}"
  echo "=== ${tag}: ${ckpt}"
  [ -f "${ckpt}" ] || { echo "[dbg] missing ckpt ${ckpt}"; return; }
  "${PY}" -X faulthandler -u -m wavear.eval \
    --model-args "${REPO}/wavear/pbs/model_args_2b.json" --ckpt "${ckpt}" \
    --clip "${CLIP}" --source-fps 120 --fps 16 --source-height 1080 --source-width 1920 \
    --height 720 --width 1280 --frames 17 --k-tx "${KTX}" --i-period 33 \
    --temporal-chunk 2 --pn 1M --out "${d}" \
    --tokenizer-ckpt "${TOK}" --tokenizer-sha256 "${TOK_SHA}" 2>&1 | tail -25
  local rc=$?
  echo "[dbg] ${tag} exit=${rc}"
  ls -la "${d}" | head -6
  free -g | head -3
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

one control_r03 "${R03_CKPT}"
one r04_prior "${PRIOR_CKPT}"
date
