#!/bin/bash
# Interactive preflight for the 720p job (G121, 24G): everything except the
# 720p AR forward, which is what needs the A800.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -u -m wavear.train --dry-run \
  --split-file /gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json \
  --dataset-root /gdata1/zhaojy/datasets/progvc720 \
  --ffmpeg /gdata1/zhaojy/tools/ffmpeg/ffmpeg \
  --pn 1M --frames 33 --window 8 --steps 1 --lr 1e-4 --k-tx 0,2,4,6 \
  --checkpoint-blocks \
  --out /gdata1/zhaojy/exp/ProjectInfinity/preflight720 \
  --model-args-file "${REPO}/wavear/pbs/model_args_2b.json" 2>&1 | tail -25
