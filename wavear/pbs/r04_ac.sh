#!/bin/bash
# r04 ckpt250, real entropy coder (AC): bitstream_bytes becomes a RATE, so it can
# be compared with x265 at matched bpp.  Same clips / k_tx as the raw run.
set -u
export REPO=/ghome/zhaojy/tasks/Infinity
export STEP=250
export OUT=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04/eval_ckpt250_ac
export EXTRA_ARGS="--entropy-coder ac"
exec bash /ghome/zhaojy/tasks/Infinity/wavear/pbs/eval_r04_gate.sh
