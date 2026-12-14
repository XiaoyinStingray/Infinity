#!/bin/bash
# HEVC-B (class B, 5 clips) at k8/k10 for one checkpoint.  fps comes from the file
# name (60 or 24); everything else matches the UVG protocol (16 fps, 720p, T=17).
set -u
REPO=/ghome/zhaojy/tasks/Infinity
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
B=/gdata1/zhaojy/datasets/test/HEVC/B
A_json="$REPO/wavear/pbs/model_args_2b.json"
KTX="${KTX:-8 10}"
export WAVEAR_GROUPNORM_CHUNK="${WAVEAR_GROUPNORM_CHUNK:-2}"
export WAVEAR_UPSAMPLE_CHUNK="${WAVEAR_UPSAMPLE_CHUNK:-2}"
export WAVEAR_DECODE_DEVICE="${WAVEAR_DECODE_DEVICE:-cpu}"
mkdir -p "$OUT"

for f in "$B"/*.yuv; do
  name=$(basename "$f" .yuv)
  fps=$(echo "$name" | sed -E 's/.*_([0-9]+)fps$/\1/')
  clip=$(echo "$name" | sed -E 's/_[0-9]+x[0-9]+_[0-9]+fps$//')
  for k in $KTX; do
    d="$OUT/${clip}_k${k}"
    [ -f "$d/meta.json" ] && { echo "skip $clip k$k"; continue; }
    echo "=== $clip (${fps}fps) k_tx=$k ==="
    /opt/conda/bin/python -u -m wavear.eval \
      --model-args "$A_json" --ckpt "$CKPT" \
      --clip "$f" --source-fps "$fps" --fps 16 \
      --source-height 1080 --source-width 1920 --height 720 --width 1280 \
      --frames 17 --k-tx "$k" --i-period 33 --pn 1M --out "$d" \
      --tokenizer-ckpt "${TOK_CKPT}" --tokenizer-sha256 "${TOK_SHA}" \
      ${EXTRA_ARGS:-} 2>&1 | tee "$OUT/_logs/${clip}_k${k}.log" | tail -3
  done
done
/opt/conda/bin/python -u -m wavear.eval_metrics --root "$OUT" 2>&1 | tail -12
