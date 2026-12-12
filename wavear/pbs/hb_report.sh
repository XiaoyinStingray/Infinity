#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03
/opt/conda/bin/python -u -m wavear.eval_metrics --root "$E/eval_t3_base" 2>&1 | tail -3
echo "--- r03 ---"
/opt/conda/bin/python -u -m wavear.eval_metrics --root "$E/eval_ckpt250" 2>&1 | tail -3
echo "--- frames (r03) ---"
/opt/conda/bin/python -u -m wavear.check_frame_align "$E/eval_ckpt250/HoneyBee_k8" HoneyBee
