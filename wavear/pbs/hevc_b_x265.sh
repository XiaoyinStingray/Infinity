#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/Infinity
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
exec /opt/conda/bin/python -u "$REPO/wavear/pbs/hevc_b_x265.py"
