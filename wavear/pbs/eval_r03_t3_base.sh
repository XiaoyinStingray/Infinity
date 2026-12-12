#!/bin/bash
# r03 baseline: T3-20k tokens + the FROZEN 2B, no milestone (= gamma 0 at the new
# tokenizer).  This is the denominator r03's adapters must beat; the r01/r02
# numbers were measured on the 2D VAE and are NOT comparable, because a different
# tokenizer changes both the codes and the decoder.
#
# It also answers two PLAN_r03 §2.4 diagnostics for free:
#   k_tx=13 -> every cell transmitted, no AR path -> T3's I-frame ceiling
#              (2D baseline: Beauty 0.30929 bpp / LPIPS 0.0592 / 32.64 dB)
#   k_tx=8/10 -> base 2B generating under T3 -> the "is the adapter adding
#              anything at all" reference.
#
#   env bash eval_r03_t3_base.sh          (inside the container)
set -u
# REPO pin: eval_sweep.sh defaults to the InfinityEval clone, NOT the main tree.
# A flag added to the main tree but not pulled here is silently ignored -- that
# cost two 4090 runs on 2026-12-11.  Pin it and echo the commit so every result
# file can be traced to the code that produced it.
export REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
echo "[eval] repo=${REPO} commit=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
E="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
TOK_CKPT="${TOK_CKPT:-$E/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"

export CKPT=""                      # base 2B only: no milestone, no adapters
export OUT="${OUT:-$E/ar/v1_720p_r03/eval_t3_base}"
export KTX="${KTX:-8 10 13}"
export FRAMES="${FRAMES:-17}"
# T3 (inflated 3D VAE) decodes the whole window in one call; park the AR model
# on the CPU first so T=17 fits a 24 GiB card.  No numerical effect.
export WAVEAR_FREE_MODEL_BEFORE_DECODE="${WAVEAR_FREE_MODEL_BEFORE_DECODE:-1}"
# fp32 decode peaks at ~25 GiB for T=17 (3D group_norm is not autocast-eligible).
# bf16 is the precision tok_train used; keep it identical across every r03 eval.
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
export CLIPS="${CLIPS:-Beauty Bosphorus}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT:-$TOK_CKPT}"
export TOKENIZER_SHA="${TOKENIZER_SHA:-$TOK_SHA}"
exec bash "$(dirname "$0")/eval_sweep.sh"
