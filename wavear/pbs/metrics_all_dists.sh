#!/bin/bash
# Recompute metrics (with DISTS) for the r03/r04 eval dirs.
set -u
REPO=/ghome/zhaojy/tasks/Infinity
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar
for r in v1_720p_r03/eval_hevcb v1_720p_r04/eval_hevcb v1_720p_r03/eval_ckpt250 v1_720p_r04/eval_ckpt250; do
  [ -d "$E/$r" ] || continue
  echo "=== $r ==="
  /opt/conda/bin/python -u -m wavear.eval_metrics --root "$E/$r" 2>&1 | tail -14
done
