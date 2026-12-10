#!/bin/bash
# r03 R-D gate: one milestone of exp/ar/v1_720p_r03/r01, Beauty, k_tx 8 + 10.
# Baseline (r01 ckpt1000, same clips/k_tx, 2D VAE):
#   k8  LPIPS 0.1079 @ 0.04166 bpp ; k10 LPIPS 0.0826 @ 0.08879 bpp
#   k9  LPIPS 0.0936
# Gate (PLAN_r03 §5.3): k8 <= 0.103, k9 <= 0.090, k10 <= 0.080.
#
# startdocker joins argv with spaces -> values are derived from STEP/TAG:
#   env STEP=250 TAG=ckpt250 bash eval_r03_gate.sh
set -u
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03
STEP="${STEP:-250}"
TAG="${TAG:-ckpt$STEP}"
export CKPT="${CKPT:-$E/r01/ckpt_step$STEP.pth}"
export OUT="${OUT:-$E/eval_$TAG}"
export KTX="${KTX:-8 10}"
export CLIPS="${CLIPS:-Beauty}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT-}"
export TOKENIZER_SHA="${TOKENIZER_SHA-}"
exec bash "$(dirname "$0")/eval_sweep.sh"
