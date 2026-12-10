#!/bin/bash
# Final tokenizer eval at the 20k checkpoint:
#   1) internal 200-val, T=8, paired 2D vs 3D (bits-only) -> t3_v1_eval/r03
#   2) test sets HEVC-B and UVG separately, T=8, paired -> t3_eval_test_v1/r01
# Test sources are 1920x1080 YUV; the codec input is 1280x720 (explicit resize).
set -euo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
INTERNAL=${EXP}/tokenizer/t3_v1_eval/r03
TEST=${EXP}/tokenizer/t3_eval_test_v1/r01
mkdir -p "${INTERNAL}" "${TEST}"

echo "[eval] internal 200-val T=8"
"${PY}" tools/tok_eval_ckpt.py --vae "${VAE}" --ckpt "${CKPT}" \
  --split "${SPLIT}" --clips 200 --frames 8 --start 0 --temporal-chunk 2 \
  --out "${INTERNAL}/eval_200.json"

echo "[eval] HEVC-B + UVG T=8 (separate)"
"${PY}" tools/tok_eval_test.py --vae "${VAE}" --ckpt "${CKPT}" \
  --test-root /gdata1/zhaojy/datasets/test --sets HEVC-B,UVG \
  --frames 8 --start 0 --temporal-chunk 2 --out "${TEST}/test.json"
