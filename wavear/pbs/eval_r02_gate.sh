#!/bin/bash
# r02 R-D gate: one milestone, Beauty, k_tx 8 (the point comparable with r01)
# and k_tx 10 (the knee point from TRAIN_NOTES §11.1).
#
# Usage (inside the container; startdocker joins argv with spaces, so no args
# with spaces here -- that is why the values are derived from STEP/TAG):
#   env STEP=500 TAG=ckpt500 bash eval_r02_gate.sh
set -u
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe
STEP="${STEP:-500}"
TAG="${TAG:-ckpt$STEP}"
export CKPT="${CKPT:-$E/r02/ckpt_step$STEP.pth}"
export OUT="${OUT:-$E/eval_r02_$TAG}"
export KTX="${KTX:-8 10}"
export CLIPS="${CLIPS:-Beauty}"
exec bash "$(dirname "$0")/eval_sweep.sh"
