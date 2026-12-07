#!/bin/bash
# G121 debug: exercises the exact 720p code path (per-frame window + prefix
# cache + checkpointed blocks + on-the-fly data) at pn=0.25M, which fits 24G.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -u -m wavear.train \
  --split-file /gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json \
  --dataset-root /gdata1/zhaojy/datasets/progvc720 \
  --ffmpeg /gdata1/zhaojy/tools/ffmpeg/ffmpeg \
  --pn 0.25M --frames 33 --window 8 --steps "${STEPS:-2}" --lr 1e-4 \
  --k-tx 0,2,4,6 --checkpoint-blocks --per-frame \
  --out /gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/perframe_025 \
  --model-args-file "${REPO}/wavear/pbs/model_args_2b.json" 2>&1 | tail -40
