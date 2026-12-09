#!/bin/bash
# r02 settings live here (not in the pbs `-c` string): spaces/semicolons in a
# var value would be re-split by startdocker's shell.
set -u
export NPROC=4
export CAMPAIGN=v1_720p_probe
export RUN=r02
export STEPS=1000
export LR=1e-3
export WARMUP=200
export TX_WEIGHT=0.2
export K_TX_STAGES="0.3:12,10,8 0.7:8,6 1.0:6,4"
export VAL_EVERY=250
export VAL_CLIPS=8
export K_TX=8
export MAX_MINUTES="${MAX_MINUTES:-1380}"
exec bash "$(dirname "$0")/run_probe.sh"
