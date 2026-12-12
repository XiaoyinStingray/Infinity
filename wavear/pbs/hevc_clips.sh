#!/bin/bash
# x265 reference for each UVG clip at the rates our codec uses.
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
for c in Bosphorus HoneyBee; do
  echo "=== $c ==="
  CLIP="$c" CRFS="24,28,32" /opt/conda/bin/python -u -m wavear.check_hevc_gtsame
done
