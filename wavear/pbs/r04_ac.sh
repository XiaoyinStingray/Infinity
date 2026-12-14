#!/bin/bash
# r04 ckpt250, real entropy coder (AC), 3 clips x k8/k10.
set -u
export STEP=250
export OUT=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04/eval_ckpt250_ac
export EXTRA_ARGS="--entropy-coder ac"
exec bash /ghome/zhaojy/tasks/Infinity/wavear/pbs/eval_r04_gate.sh
