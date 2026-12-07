#!/bin/bash
# G121 debug of the 720p code path (per-frame window + prefix cache +
# checkpointed blocks + on-the-fly data).  G121 currently has only ~6.5 GiB
# free per GPU (two other 17.5 GiB processes), so this uses the 152M random
# trunk; the 2B memory question is what the A800 run answers.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -u -m wavear.train \
  --random --model-type infinity_layer12_po2 \
  --split-file /gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json \
  --dataset-root /gdata1/zhaojy/datasets/progvc720 \
  --ffmpeg /gdata1/zhaojy/tools/ffmpeg/ffmpeg \
  --pn 0.25M --frames 33 --window 8 --steps "${STEPS:-2}" --lr 1e-3 \
  --k-tx 0,2,4,6 --checkpoint-blocks --per-frame --train-head \
  --milestones "${STEPS:-2}" \
  --out /gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/perframe_025 \
  --model-args-file "${REPO}/wavear/pbs/model_args_vae_only.json" 2>&1 | tail -30
