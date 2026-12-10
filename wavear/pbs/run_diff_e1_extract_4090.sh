#!/bin/bash
# E1 extraction on 4x4090D: 4 clip-level shards, one process per GPU (~15 min).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/e1_arprofile/r02}
CKPT=${CKPT:-${EXP}/ar/v1_720p_probe/r02/ckpt_step1000.pth}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
K_TX=${K_TX:-4,6,8}
FRAMES=${FRAMES:-17}
CLIPS=${CLIPS:-"hevc_b:BasketballDrive,BQTerrace,Cactus uvg:Beauty,Bosphorus,HoneyBee"}
SHARDS=${SHARDS:-4}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2
[ -f "${CKPT}" ] || { echo "[e1] missing ${CKPT}" >&2; exit 2; }
echo "[e1] out=${OUT} ckpt=${CKPT} k_tx=${K_TX} shards=${SHARDS} $(date -u +%FT%TZ)"

pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  "${PY}" -u tools/diff_ar_extract.py \
    --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
    --ckpt "${CKPT}" --pn 1M --frames "${FRAMES}" --i-period 33 \
    --k-tx "${K_TX}" --clips "${CLIPS}" \
    --shard "${i}/${SHARDS}" --gpu "${i}" --skip-existing --out "${OUT}" \
    > "${OUT}/shard${i}.log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "[e1] done status=${status} $(date -u +%FT%TZ)"
for i in $(seq 0 $((SHARDS - 1))); do echo "--- shard${i} ---"; tail -3 "${OUT}/shard${i}.log"; done
exit ${status}
