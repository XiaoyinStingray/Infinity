#!/bin/bash
# gamma=0 denominator for the r03 gate.  CPU decode: the GPU path lands ~0.2 GiB
# over 23.6 GiB on this (checkpoint-free) configuration and there is no reason to
# fight it -- the decode is ~6 min/clip vs ~8 s, and the AR loop dominates anyway.
set -u
export KTX="8 10"
export CLIPS="Beauty Bosphorus"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cpu
exec bash "$(dirname "$0")/eval_r03_t3_base.sh"
