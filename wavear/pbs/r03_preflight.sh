#!/bin/bash
# Gate-0 preflight for r03 (AGENTS §7.1: random small trunk, never the 2B).
#
# Exercises everything r03 changed, without weights and without a 4x A800 job:
#   32-shaped adapter stack (adapter_every=1), P-only LoRA, P-only input
#   adapter, P head copy, L_rate(tx 1.0 / suffix 0.25) + L_rec + L_temporal,
#   per-scale metrics, checkpoint + optimizer + resume, I-frame purity probe.
#
#   ssh G121 env CUDA_VISIBLE_DEVICES=0,1 bash <clone>/wavear/pbs/on_g121_ar.sh \
#       bash <clone>/wavear/pbs/r03_preflight.sh
set -u
set -o pipefail

REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
export REPO
export NPROC="${NPROC:-2}"
export PN="${PN:-0.25M}"
export FRAMES="${FRAMES:-8}"
export WINDOW="${WINDOW:-2}"
export STEPS="${STEPS:-3}"
export OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/r03_preflight}"
export SMALL_MODEL="${SMALL_MODEL:-1}"
export CAMPAIGN="${CAMPAIGN:-_debug}"
export RUN="${RUN:-r03_preflight}"
export TOKENIZER_CKPT="${TOKENIZER_CKPT:-}"   # Gate 0 uses the stock 2D VAE
export MAX_MINUTES="${MAX_MINUTES:-40}"

# small model -> keep it cheap but exercise every knob
export ADAPTER_EVERY="${ADAPTER_EVERY:-1}"
export LORA_RANK="${LORA_RANK:-4}"
export LORA_ALPHA="${LORA_ALPHA:-8}"
export INPUT_ADAPTER=1
export P_HEAD=1
export LR="${LR:-5e-4}"
export LR_INPUT="${LR_INPUT:-1e-3}"
export LR_LORA="${LR_LORA:-2e-4}"
export WARMUP="${WARMUP:-2}"
export TX_WEIGHT=1.0
export SUFFIX_WEIGHT=0.25
export LAMBDA_REC="${LAMBDA_REC:-0.5}"
export LAMBDA_TEMPORAL="${LAMBDA_TEMPORAL:-0.025}"
export LAMBDA_RAMP="${LAMBDA_RAMP:-2}"
export K_TX="${K_TX:-6}"
export K_TX_STAGES="${K_TX_STAGES:-0.5:8,6 1.0:8,6,4}"
export VAL_EVERY="${VAL_EVERY:-2}"
export VAL_CLIPS="${VAL_CLIPS:-1}"
export VAL_K_TX="${VAL_K_TX:-6}"
export VAL_DECODE_CLIPS="${VAL_DECODE_CLIPS:-1}"
export NO_REPLACE=1
export VERIFY_I_FRAME=1

mkdir -p "${OUT}"
exec bash "${REPO}/wavear/pbs/run_r03.sh"
