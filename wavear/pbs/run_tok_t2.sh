#!/bin/bash
# T2 5k-clip jitter diagnostic (not a formal tokenizer run; PLAN §3.2).
# One GPU is enough: 5000 x 33 frames, 2D VAE, no backward.
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"

OUT=${OUT:-${EXP}/tokenizer/t2_jitter_v1/r01}
mkdir -p "${OUT}"
"${PY}" tools/tok_t2_jitter.py \
  --vae "${VAE}" \
  --split "${SPLIT}" \
  --split-key "${SPLIT_KEY:-train}" \
  --max-clips "${MAX_CLIPS:-5000}" \
  --frames "${FRAMES:-33}" \
  --start-mode random \
  --seed "${SEED:-0}" \
  --shard "${SHARD:-0}" \
  --num-shards "${NUM_SHARDS:-1}" \
  --save-every 100 \
  --out "${OUT}/jitter.json"
