#!/bin/bash
# E2 on-policy cache on 4x4090D: 4 clip-level shards, one process per GPU.
#   ssh ghead
#   cd /ghome/zhaojy/tasks/Infinity-diff
#   qsub -q batch wavear/pbs/diff_e2_cache_4090.pbs
# Resume: resubmit (--skip-existing).  Env: CKPT / CLIPS / K_TX / OUT / FRAMES
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/e2_cache/r02}
CKPT=${CKPT:-${EXP}/ar/v1_720p_probe/r02/ckpt_step1000.pth}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
CLIPS=${CLIPS:-200}
K_TX=${K_TX:-8}
FRAMES=${FRAMES:-17}
SHARDS=${SHARDS:-4}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2

if [ ! -f "${CKPT}" ]; then echo "[cache] missing ${CKPT}" >&2; exit 2; fi
echo "[cache] repo=${REPO} out=${OUT} ckpt=${CKPT} clips=${CLIPS} k_tx=${K_TX} shards=${SHARDS}"
echo "[cache] start $(date -u +%FT%TZ)"

pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  "${PY}" -u tools/diff_ar_cache.py \
    --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
    --ckpt "${CKPT}" \
    --clips "${CLIPS}" --frames "${FRAMES}" --i-period 33 \
    --k-tx "${K_TX}" --shard "${i}/${SHARDS}" --gpu "${i}" \
    --skip-existing --out "${OUT}" \
    > "${OUT}/shard${i}.log" 2>&1 &
  pids+=($!)
done

status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "[cache] done status=${status} $(date -u +%FT%TZ)"
for i in $(seq 0 $((SHARDS - 1))); do
  echo "--- shard${i} (tail) ---"; tail -3 "${OUT}/shard${i}.log" 2>/dev/null
done
exit ${status}
