#!/bin/bash
# Truncation (=ProGVC) baseline LPIPS for every eval dir of the two milestone roots.
# Metrics (full decode) are already written by the sweeps; this only needs the
# zero-suffix decode, which uses the tokenizer alone.
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03
for r in eval_ckpt250 eval_ckpt500; do
  [ -d "$E/$r" ] || continue
  echo "=== truncation $r ==="
  /opt/conda/bin/python -u "$REPO/wavear/pbs/zs_all.py" "$E/$r" || echo "FAILED $r"
done
