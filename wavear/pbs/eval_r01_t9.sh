#!/bin/bash
# r01 (2D VAE) reference at T=9, for the r03 gate if T3 forces T=9 on 24 GiB.
# Same clips / same k_tx / same eval code as the T3 runs, so the pair is
# like-for-like; it is NOT comparable to the published T=17 table.
set -u
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe
export CKPT="${CKPT:-$E/r01/ckpt_step1000.pth}"
export OUT="${OUT:-$E/eval_r01_t9}"
export KTX="${KTX:-8 10}"
export CLIPS="${CLIPS:-Beauty Bosphorus}"
export FRAMES="${FRAMES:-9}"
exec bash "$(dirname "$0")/eval_sweep.sh"
