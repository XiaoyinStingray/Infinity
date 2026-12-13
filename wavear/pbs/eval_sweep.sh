#!/bin/bash
# AR's own eval of ckpt_step1000: UVG clips x k_tx {4,6,8,13}.
# k_tx=13 = every scale transmitted = the I-only / image-codec baseline.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages | head -1):${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
# CKPT="" (explicitly empty) = gamma=0 control: base 2B, no milestone loaded
CKPT="${CKPT-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r01/ckpt_step1000.pth}"
if [ -z "${CKPT}" ]; then
  OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r01_gamma0}"
  KTX="${KTX:-4 6 8}"
else
  OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r01_ckpt1000}"
  KTX="${KTX:-4 6 8 13}"
# eval clip length.  17 = the published table; 9 is the 24 GiB (4090D) fallback:
# T3 is an inflated 3D VAE with no temporal cache API, so the whole window is
# encoded/decoded at once and 17 frames needs >24 GiB.
FRAMES="${FRAMES:-17}"
# 3D Conv slices per call; 1 halves the activation peak (identical math)
TEMPORAL_CHUNK="${TEMPORAL_CHUNK:-2}"
fi
CLIPS="${CLIPS:-Beauty Bosphorus HoneyBee}"
# tokenizer pin (T3 package); empty = the stock 2D VAE (r01/r02 comparisons)
TOKENIZER_CKPT="${TOKENIZER_CKPT-}"
TOKENIZER_SHA="${TOKENIZER_SHA-}"
TOK_ARGS=()
[ -n "${TOKENIZER_CKPT}" ] && TOK_ARGS+=(--tokenizer-ckpt "${TOKENIZER_CKPT}")
[ -n "${TOKENIZER_SHA}" ] && TOK_ARGS+=(--tokenizer-sha256 "${TOKENIZER_SHA}")
# extra eval.py flags (r04: --entropy-coder ac / --prior-suffix 0 ...)
EXTRA_ARGS="${EXTRA_ARGS:-}"
UVG=/gdata1/zhaojy/datasets/test/UVG
mkdir -p "${OUT}"

for c in ${CLIPS}; do
  for k in ${KTX}; do
    d="${OUT}/${c}_k${k}"
    [ -f "${d}/meta.json" ] && { echo "skip ${c} k${k}"; continue; }
    echo "=== ${c} k_tx=${k} ==="
    # full log per run: `tail -4` used to hide the traceback of every failure
    mkdir -p "${OUT}/_logs"
    "${PY}" -u -m wavear.eval \
      --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
      --ckpt "${CKPT}" \
      --clip "${UVG}/${c}_1920x1080_120fps_420_8bit_YUV.yuv" \
      --source-fps 120 --fps 16 --source-height 1080 --source-width 1920 \
      --height 720 --width 1280 --frames "${FRAMES}" --k-tx "${k}" --i-period 33 \
      --temporal-chunk "${TEMPORAL_CHUNK:-2}" --pn 1M --out "${d}" "${TOK_ARGS[@]}" ${EXTRA_ARGS} 2>&1 | tee "${OUT}/_logs/${c}_k${k}.log" | tail -4
  done
done

echo "=== metrics ==="
"${PY}" -u -m wavear.eval_metrics --root "${OUT}" 2>&1 | tail -20
