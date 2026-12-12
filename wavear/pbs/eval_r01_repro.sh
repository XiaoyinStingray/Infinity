#!/bin/bash
# Numeric anchor: re-run the *published* r01 number with the current pipeline.
# r01 ckpt1000 on the 2D VAE at T=17 / Beauty / k8 was 0.04166 bpp / LPIPS 0.1079.
# If this reproduces, the eval code has not drifted; if not, no r03 number is
# trustworthy.  Cheap and fits any 24 GiB card.
set -u
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe
export CKPT="$E/r01/ckpt_step1000.pth"
export OUT="${OUT:-$E/eval_r01_repro}"
export KTX="${KTX:-8}"
export CLIPS="${CLIPS:-Beauty}"
export FRAMES="${FRAMES:-17}"
exec bash "$(dirname "$0")/eval_sweep.sh"
