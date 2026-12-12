#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r01_ckpt1000
for c in HoneyBee Beauty; do
  /opt/conda/bin/python -u -m wavear.check_frame_align "$E/${c}_k8" "$c"
done
