#!/bin/bash
# r02 final eval: the four working points the r03 plan compares against
# (r03 PLAN §5.3 uses k4/k6/k8/k10; k13 is I-only and has no adapter path).
#   env bash eval_r02_final.sh
set -u
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe
export CKPT="${CKPT:-$E/r02/ckpt_step1000.pth}"
export OUT="${OUT:-$E/eval_r02_ckpt1000}"
export KTX="4 6 8 10"
export CLIPS="${CLIPS:-Beauty Bosphorus}"
exec bash "$(dirname "$0")/eval_sweep.sh"
