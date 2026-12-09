#!/bin/bash
# R-P knee scan: r01 ckpt1000 only measured k_tx in {4,6,8,13}. The knee is very
# likely in 9-12 (k8 = 0.042 bpp / LPIPS 0.108, k13 = 0.309 / 0.059). If k10-k11
# give 0.08-0.12 bpp at LPIPS 0.07-0.08, that -- not k8 -- is the number worth
# reporting as "our absolute value".
set -u
export CKPT="${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r01/ckpt_step1000.pth}"
export OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r01_knee}"
export KTX="${KTX:-9 10 11 12}"
export CLIPS="${CLIPS:-Beauty Bosphorus}"
exec bash "$(dirname "$0")/eval_sweep.sh"
