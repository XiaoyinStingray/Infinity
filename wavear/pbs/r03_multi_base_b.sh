#!/bin/bash
# Remaining gamma=0 points for tonight's table (k4/k6/k9; k8/k10 are done).
set -u
export KTX="4 6 9"
export CLIPS="Beauty Bosphorus"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cpu
exec bash "$(dirname "$0")/eval_r03_t3_base.sh"
