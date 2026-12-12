#!/bin/bash
# Same sweep on the frozen 2B with NO milestone: the gamma=0 denominator.
set -u
export KTX="4 6 8 9 10"
export CLIPS="Beauty Bosphorus"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cuda
exec bash "$(dirname "$0")/eval_r03_t3_base.sh"
