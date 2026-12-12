#!/bin/bash
# Recompute metrics for an existing eval dir.  Deliberately does NOT put the venv
# on PYTHONPATH: wavear.eval_metrics inserts it itself (only the lpips dir), which
# is the combination that actually loads the pre-downloaded weights.
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
exec /opt/conda/bin/python -u -m wavear.eval_metrics --root "${ROOT:?}"
