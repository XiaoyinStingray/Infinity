#!/bin/bash
# gamma=0 control: base 2B only, no milestone -> measures what r01's adapter added.
# The container does not inherit env from the ssh line, so set it here.
set -u
export CKPT=""
export OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/eval_r01_gamma0}"
export KTX="${KTX:-4 6 8}"
exec bash "$(dirname "$0")/eval_sweep.sh"
