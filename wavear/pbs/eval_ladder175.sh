#!/bin/bash
# Is our I-frame floor our own fault?  The 2B was pretrained on h/w ratios that
# include 1.75 (latent 48x84 = 1344x768).  Our codec runs 16:9 = 0.5625
# (latent 45x80), a ladder registered at runtime and never seen in pretraining.
#
# k_tx=13 transmits every cell, so there is NO adapter path: this measures the
# frozen 2B + VAE only (gamma=0, no milestone -- a milestone trained at 45x80
# cannot load into a 48x84 grid anyway).
#   compare: eval_r01_ckpt1000/<clip>_k13 and eval_r01_gamma0 (1280x720)
# The decode filter resizes to out H/W, so both arms are scored at their own
# resolution and bpp stays comparable (bits per pixel).
set -u
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages | head -1):${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_gamma0_ladder175}"
CLIPS="${CLIPS:-Beauty HoneyBee}"
KTX="${KTX:-13}"
H="${H:-768}"
W="${W:-1344}"
RATIO="${RATIO:-0.571}"  # stock key for 768x1344; 0.5625 is our 1280x720
UVG=/gdata1/zhaojy/datasets/test/UVG
mkdir -p "${OUT}"

for c in ${CLIPS}; do
  for k in ${KTX}; do
    d="${OUT}/${c}_k${k}"
    [ -f "${d}/meta.json" ] && { echo "skip ${c} k${k}"; continue; }
    echo "=== ${c} k_tx=${k} @ ${W}x${H} (h/w=$(python3 -c "print($H/$W)")) ==="
    "${PY}" -u -m wavear.eval \
      --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
      --ckpt "" \
      --clip "${UVG}/${c}_1920x1080_120fps_420_8bit_YUV.yuv" \
      --source-fps 120 --fps 16 --source-height 1080 --source-width 1920 \
      --height "${H}" --width "${W}" --h-div-w "${RATIO}" --frames 17 --k-tx "${k}" --i-period 33 \
      --pn 1M --out "${d}" 2>&1 | tail -3
  done
done

echo "=== metrics ==="
"${PY}" -u -m wavear.eval_metrics --root "${OUT}" 2>&1 | tail -8
