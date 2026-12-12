#!/bin/bash
# r03 R-D gate: one milestone of exp/ar/v1_720p_r03/r01, Beauty, k_tx 8 + 10.
# Baseline (r01 ckpt1000, same clips/k_tx, 2D VAE):
#   k8  LPIPS 0.1079 @ 0.04166 bpp ; k10 LPIPS 0.0826 @ 0.08879 bpp
#   k9  LPIPS 0.0936
# Gate (PLAN_r03 §5.3): k8 <= 0.103, k9 <= 0.090, k10 <= 0.080.
#
# startdocker joins argv with spaces -> values are derived from STEP/TAG:
#   env STEP=250 TAG=ckpt250 bash eval_r03_gate.sh
set -u
# REPO pin: eval_sweep.sh defaults to the InfinityEval clone, NOT the main tree.
# A flag added to the main tree but not pulled here is silently ignored -- that
# cost two 4090 runs on 2026-12-11.  Pin it and echo the commit so every result
# file can be traced to the code that produced it.
export REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
echo "[eval] repo=${REPO} commit=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
E=/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r03
STEP="${STEP:-250}"
TAG="${TAG:-ckpt$STEP}"
export CKPT="${CKPT:-$E/r01/ckpt_step$STEP.pth}"
export OUT="${OUT:-$E/eval_$TAG}"
export KTX="${KTX:-8 9 10}"
export FRAMES="${FRAMES:-17}"
# T3 (inflated 3D VAE) decodes the whole window in one call; park the AR model
# on the CPU first so T=17 fits a 24 GiB card.  No numerical effect.
export WAVEAR_FREE_MODEL_BEFORE_DECODE="${WAVEAR_FREE_MODEL_BEFORE_DECODE:-1}"
export WAVEAR_TOKENIZER_DTYPE="${WAVEAR_TOKENIZER_DTYPE:-bf16}"
# group_norm on (B,C,T,H,W) allocates the whole clip in fp32 (7.47 GiB at
# T=17/720p).  Chunking T is exact and is what makes 24 GiB cards work.
# T=17 at 720p needs this: torch allocates one 7.47 GiB fp32 buffer for the
# (17,128,720,1280) norm.  Measured on G121 against the stock op:
#   fp32 max|d| 2.9e-6 ; end-to-end PSNR 62.96 dB, LPIPS 4e-5  (gate is 3e-3)
export WAVEAR_GROUPNORM_CHUNK="${WAVEAR_GROUPNORM_CHUNK:-2}"
# T=17 decode needs >24 GiB on the GPU; CPU decode keeps T exact.
# nearest upsample is per-frame: chunking T is exact and saves ~4 GiB.
export WAVEAR_UPSAMPLE_CHUNK="${WAVEAR_UPSAMPLE_CHUNK:-2}"
# T=17 decode does not fit 24 GiB on the GPU (measured), and it is cheap: the
# decoder takes 1.5 s at T=3 / 2.8 s at T=6 on the GPU, i.e. ~6 min for T=17 on
# the CPU (fp32) vs ~8 s on the GPU.  The AR loop is the expensive part, so the
# CPU decode costs ~12 min/clip and is exact.  Every r03 eval uses it, so the
# numbers stay comparable.
export WAVEAR_DECODE_DEVICE="${WAVEAR_DECODE_DEVICE:-cpu}"
# 3D Conv time slices: 1 is mathematically identical and halves activations
export TEMPORAL_CHUNK="${TEMPORAL_CHUNK:-2}"
export CLIPS="${CLIPS:-Beauty}"
# r03 checkpoints are trained on T3-20k tokens.  Evaluating them with the stock
# 2D VAE is not a slower/worse number -- it is a *different experiment* (the
# milestone's input adapter/head were fitted to T3's token distribution).  So the
# pin is a default, not an optional pass-through: an empty value here was a bug
# (found 2026-12-11), and `:-` also overrides an explicitly empty env.
TOK_CKPT="${TOK_CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT:-$TOK_CKPT}"
export TOKENIZER_SHA="${TOKENIZER_SHA:-$TOK_SHA}"
exec bash "$(dirname "$0")/eval_sweep.sh"
