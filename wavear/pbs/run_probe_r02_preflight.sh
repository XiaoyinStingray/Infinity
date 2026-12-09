#!/bin/bash
# 2-rank DDP preflight of the r02 code path (random 152M trunk, 0.25M, 3 steps).
# Exercises: DDP wrap, forward(per_frame=...), tx_weight loss, k_tx curriculum,
# val_fn, milestones, wall-clock guard -- without a 2B or an A800.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/preflight_r02}"
/opt/conda/bin/torchrun --nproc_per_node=2 --master_port=29511 -m wavear.train --ddp \
  --random --model-type infinity_layer12_po2 \
  --pn 0.25M --frames 8 --window 2 --steps 3 --lr 1e-3 --warmup 2 \
  --tx-weight 0.2 --k-tx-stages "0.3:8,7,6" \
  --val-every 2 --val-clips 1 \
  --split-file /gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json \
  --dataset-root /gdata1/zhaojy/datasets/progvc720 \
  --ffmpeg /gdata1/zhaojy/tools/ffmpeg/ffmpeg \
  --checkpoint-blocks --per-frame \
  --out "${OUT}" \
  --model-args-file "${REPO}/wavear/pbs/model_args_vae_only.json" 2>&1 | tail -30
