#!/bin/bash
# r03 gate across several k_tx on the same clips (bpp / LPIPS / t-LPIPS table).
set -u
export KTX="4 6 8 9 10"
export CLIPS="Beauty Bosphorus"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=2
export WAVEAR_DECODE_DEVICE=cuda
exec bash "$(dirname "$0")/eval_r03_gate.sh"
