#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
exec /opt/conda/bin/python -m wavear.check_gn_numbers
