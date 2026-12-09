#!/bin/bash
# R-D gate for r02 (LPIPS is the gate, PSNR is recorded only -- AGENTS §7.6).
# Baseline: r01 ckpt1000, same clip / same k_tx: LPIPS 0.1079 @ bpp 0.04166.
#   <=0.103  -> keep training to 1000
#   0.103-0.107 -> wait for step 500
#   >=0.107  -> stop, the gap is capacity (LoRA), not lr/steps
# The container does not inherit env, so everything is set here.
set -u
export CKPT="${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r02/ckpt_step250.pth}"
export OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r02_ckpt250}"
export KTX="${KTX:-8}"
export CLIPS="${CLIPS:-Beauty}"
exec bash "$(dirname "$0")/eval_sweep.sh"
