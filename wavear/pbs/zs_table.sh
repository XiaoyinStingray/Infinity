#!/bin/bash
# Truncation (=ProGVC) baseline LPIPS for every eval dir of the given root.
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03
for r in eval_ckpt250 eval_ckpt500; do
  [ -d "$E/$r" ] || continue
  echo "=== metrics $r ==="
  /opt/conda/bin/python -u -m wavear.eval_metrics --root "$E/$r" 2>&1 | tail -20
  echo "=== truncation $r ==="
  /opt/conda/bin/python -u "$REPO/wavear/pbs/zs_all.py" "$E/$r"
done
