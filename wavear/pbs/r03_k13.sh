#!/bin/bash
set -u
export KTX="13"
export CLIPS="Beauty"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cpu
exec bash "$(dirname "$0")/eval_r03_t3_base.sh"
