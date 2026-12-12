#!/bin/bash
# Recompute metrics for an existing eval dir (LPIPS weights live in the venv).
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
exec /opt/conda/bin/python -u -m wavear.eval_metrics --root "${ROOT:?}"
