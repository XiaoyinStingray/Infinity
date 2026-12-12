#!/bin/bash
# HoneyBee decides whether the Bosphorus regression is a one-clip thing.
set -u
export KTX="8"
export CLIPS="HoneyBee"
export WAVEAR_GROUPNORM_CHUNK=1
export WAVEAR_UPSAMPLE_CHUNK=1
export WAVEAR_DECODE_DEVICE=cpu
exec bash "$(dirname "$0")/eval_r03_t3_base.sh"
