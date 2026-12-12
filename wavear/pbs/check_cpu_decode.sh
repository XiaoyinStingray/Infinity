#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
exec /opt/conda/bin/python -u -m wavear.check_cpu_decode
