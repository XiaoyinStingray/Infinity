#!/bin/bash
# Recompute metrics for an existing eval dir (LPIPS weights live in the venv).
# The venv goes on PYTHONPATH exactly like eval_sweep.sh does -- that is the
# configuration that worked for every r01/r02 eval.
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
VENV="$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1)"
export PYTHONPATH="$REPO:${VENV:-}:${PYTHONPATH:-}"
exec /opt/conda/bin/python -u -m wavear.eval_metrics --root "${ROOT:?}"
