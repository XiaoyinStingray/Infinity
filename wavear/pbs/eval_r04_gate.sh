#!/bin/bash
# r04 R-D gate: one milestone x {HoneyBee (main), Beauty (no regression), Bosphorus}.
#
# Every row carries the four columns PLAN_r04 §9 requires:
#   ours / copy_prev / trunc@matched_bpp / x265@same_bpp
# `acc_copy_*` and `p_copy` come out of meta.json (they are decoder-side, so they
# are legal under I4: no GT reaches the decoder).
#
# Stage 0 (the decisive one, zero training):
#   CKPT=<r03_best + calibrated prior>  (tools/calib_resid_prior.py --out)
# and read HoneyBee k8 LPIPS against `max(1.25*F, 0.06)`; F is P0-2's
# copy-decode floor (Tokenizer).  If stage 0 passes, the 250-step job is an
# improvement, not a rescue (PLAN_r04 §7).
#
#   env STEP=250 bash eval_r04_gate.sh            # r04 ckpt250
#   env CKPT=/path/calib.pth TAG=prior0 bash eval_r04_gate.sh
set -u
export REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
echo "[eval] repo=${REPO} commit=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04
STEP="${STEP:-250}"
TAG="${TAG:-ckpt$STEP}"
export CKPT="${CKPT:-$E/r01/ckpt_step$STEP.pth}"
export OUT="${OUT:-$E/eval_$TAG}"
export KTX="${KTX:-8 10}"
export FRAMES="${FRAMES:-17}"
export CLIPS="${CLIPS:-HoneyBee Beauty Bosphorus}"
export WAVEAR_FREE_MODEL_BEFORE_DECODE="${WAVEAR_FREE_MODEL_BEFORE_DECODE:-1}"
export WAVEAR_TOKENIZER_DTYPE="${WAVEAR_TOKENIZER_DTYPE:-bf16}"
export WAVEAR_GROUPNORM_CHUNK="${WAVEAR_GROUPNORM_CHUNK:-2}"
export WAVEAR_UPSAMPLE_CHUNK="${WAVEAR_UPSAMPLE_CHUNK:-2}"
export WAVEAR_DECODE_DEVICE="${WAVEAR_DECODE_DEVICE:-cpu}"
export TEMPORAL_CHUNK="${TEMPORAL_CHUNK:-2}"
TOK_CKPT="${TOK_CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT:-$TOK_CKPT}"
export TOKENIZER_SHA="${TOKENIZER_SHA:-$TOK_SHA}"
# AC is opt-in: it must be verified against raw on one point first (the entropic
# gain goes to `bitstream_bytes`; `rate_bpp_ideal` already tracks it).
export EXTRA_ARGS="${EXTRA_ARGS:---entropy-coder raw}"
exec bash "$(dirname "$0")/eval_sweep.sh"
