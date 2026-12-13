#!/bin/bash
# ckpt500 on the three UVG clips, same k_tx grid as the ckpt250 table.
set -u
export STEP=500
export KTX="4 6 8 9 10"
export CLIPS="Beauty Bosphorus HoneyBee"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=2
export WAVEAR_DECODE_DEVICE=cuda
exec bash "$(dirname "$0")/eval_r03_gate.sh"
