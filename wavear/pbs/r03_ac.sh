#!/bin/bash
# r03 ckpt250 (AR v0), same clips / k_tx, real entropy coder -> matched-bpp table.
set -u
export REPO=/ghome/zhaojy/tasks/Infinity
export CKPT=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03/r01/ckpt_step250.pth
export OUT=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03/eval_ckpt250_ac
export KTX="8 10"
export CLIPS="HoneyBee Beauty Bosphorus"
export FRAMES=17
export WAVEAR_GROUPNORM_CHUNK=2
export WAVEAR_UPSAMPLE_CHUNK=2
export WAVEAR_DECODE_DEVICE=cpu
export EXTRA_ARGS="--entropy-coder ac"
exec bash /ghome/zhaojy/tasks/InfinityEval/wavear/pbs/eval_sweep.sh
