#!/bin/bash
# r05 launcher: residual-bit target (PLAN_r05).  Thin wrapper over run_r04.sh so
# there is still ONE training path.
#
#   WARM_START=<r03 ckpt250> STEPS=250 RUN=r01 bash run_r05.sh
#
# r05 = d = b XOR b_prev on P frames, b_prev fed through M1, no gate, no
# calibration.  Everything else is r03's recipe.
set -euo pipefail
: "${WARM_START:?WARM_START must point at r03 ckpt250 (PLAN_r05 §6)}"
export CAMPAIGN="${CAMPAIGN:-v1_720p_r05}"
export RUN="${RUN:-r01}"
export RESIDUAL_BITS=1
export RESIDUAL_INPUT="${RESIDUAL_INPUT:-1}"   # M1 carries b_prev into hidden
export RESID_STREAMS="${RESID_STREAMS:-3}"
export STATIC_WIN="${STATIC_WIN:-0.3}"         # §4.5: 30% static windows
export P_BIAS_INIT="${P_BIAS_INIT:-8}"         # §4.2: train flip marginal
export REF_JITTER="${REF_JITTER:-0.05}"        # §4.3: same r for input and target
export PER_TOKEN_GATE=0                        # r04 M3 stays off
export LR_RESID="${LR_RESID:-1e-3}"
export LAMBDA_TEMPORAL="${LAMBDA_TEMPORAL:-0.025}"
export LAMBDA_CALIBRATE=0                      # §6: no lambda calibration
exec bash "$(dirname "$0")/run_r04.sh" "$@"
