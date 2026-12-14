#!/bin/bash
# r04 launcher: r03 best milestone + differential reference + calibrated copy
# prior (docs/groups/ar/PLAN_r04.md).  Thin wrapper: every knob and every default
# lives in run_r03.sh, which keeps ONE training path instead of a fork.
#
# Warm start is mandatory here: r04 is r03 + two interface changes, so it must
# load an r03 milestone (never a random init, never a cold 2B).
#
#   WARM_START=/gdata1/.../v1_720p_r03/r01/ckpt_step250.pth \
#   STEPS=250 MILESTONES=250 RUN=r01 bash run_r04.sh
#
# Segments (PLAN_r04 §6.3): 0->250, then 250->500 (START_STEP=250 RESUME=<ckpt250>),
# and 500->1000 only if 500 is still improving.
set -euo pipefail

: "${WARM_START:?WARM_START must point at the r03 best milestone (PLAN_r04 §5)}"
export CAMPAIGN="${CAMPAIGN:-v1_720p_r04}"
export RUN="${RUN:-r01}"
# M1 + M2 on; M3 off for stage 1 so the 250-step read is one mechanism, not
# three (PLAN_r04 §6.3 / review S2); s0/a/b are calibrated, not learned.
export RESIDUAL_INPUT="${RESIDUAL_INPUT:-1}"
export RESID_PRIOR="${RESID_PRIOR:-1}"
export PRIOR_SUFFIX="${PRIOR_SUFFIX:-1}"
export PER_TOKEN_GATE="${PER_TOKEN_GATE:-0}"
export REF_JITTER="${REF_JITTER:-0.05}"
export LR_RESID="${LR_RESID:-1e-3}"
export PRIOR_LR="${PRIOR_LR:-0}"
# lambda_t stays at 0.025: it is a latent L1 term two orders below the CE, so
# 0.05 buys no absolute number and only confounds the r03 comparison (PLAN_r04 §5)
export LAMBDA_TEMPORAL="${LAMBDA_TEMPORAL:-0.025}"
# r05 knobs stay off here; run_r05.sh turns them on (PLAN_r05 §6).
export RESIDUAL_BITS="${RESIDUAL_BITS:-0}"
export STATIC_WIN="${STATIC_WIN:-0}"
export P_BIAS_INIT="${P_BIAS_INIT:-0}"

exec bash "$(dirname "$0")/run_r03.sh" "$@"
