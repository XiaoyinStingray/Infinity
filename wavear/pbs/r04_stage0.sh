#!/bin/bash
# r04 STAGE 0 -- the three numbers that decide whether r04 can solve the problem,
# all on ONE GPU, no training:
#
#   (1) P0-1 probe   : per-scale acc of "copy the previous frame's code" + H(acc)
#   (2) calibration  : fit (a_k, b_k) on val, s0 = minimum codelength, and write
#                      them into a NEW copy of the r03 milestone (r03 untouched)
#   (3) eval         : the zero-training r04 codec on HoneyBee + Beauty, k8/k10
#
# How to read the output (see docs/groups/ar/R04_IMPL.md 4.3):
#   * probe fine-scale acc >= 0.97 -> the rate can collapse; 0.85-0.97 -> quality
#     only; any scale < 0.5 -> sign / code-domain bug, stop and fix it.
#   * eval acc_copy_tx >= 0.85     -> M2 engaged at all
#   * HoneyBee k8 LPIPS vs max(1.25*F, 0.06) (F = P0-2, Tokenizer)
#   * Beauty   k8 LPIPS <= 0.072   -> no regression on moving content
#
# Nothing here writes into the r03 run directory, and nothing pulls the training
# tree: run it from a worktree of the r04 branch so the job that is still
# training r03 keeps the code it started with.
set -u
set -o pipefail

REPO="${REPO:-/ghome/zhaojy/tasks/Infinity-r04}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
UVG="${UVG:-/gdata1/zhaojy/datasets/test/UVG}"
PY="${PY:-/opt/conda/bin/python}"
OUT="${OUT:-$EXP/ar/v1_720p_r04}"
TOK="${TOK:-$EXP/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
# calibration clips come from the frozen split's *val* half (never UVG = test)
SPLIT="${SPLIT:-$EXP/progvc720_split.json}"
VAL_CLIPS="${VAL_CLIPS:-16}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
# ckpt250 on purpose: every r04 gate is written against the *ckpt250* table
# (Beauty k8 0.0698 / Bosphorus 0.2190 / HoneyBee 0.2644), so using 500 here
# would move the denominator. ckpt500's rate_bpp_ideal is also slightly worse on
# Beauty (0.04437 vs 0.04281), so 250 is both the reference and the better base.
R03_CKPT="${R03_CKPT:-$EXP/ar/v1_720p_r03/r01/ckpt_step250.pth}"
ARGS="${ARGS:-$REPO/wavear/pbs/model_args_2b.json}"

VENV_SITE="$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1)"
export PYTHONPATH="${REPO}:${VENV_SITE:-}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# T=17 at 720p: the 3D VAE wants ~20 GiB for the encode alone, so chunk the
# group_norm and keep the decode on the CPU (identical math, see eval_r03_gate.sh)
export WAVEAR_GROUPNORM_CHUNK="${WAVEAR_GROUPNORM_CHUNK:-1}"
export WAVEAR_UPSAMPLE_CHUNK="${WAVEAR_UPSAMPLE_CHUNK:-1}"
export WAVEAR_DECODE_DEVICE="${WAVEAR_DECODE_DEVICE:-cpu}"
export WAVEAR_FREE_MODEL_BEFORE_DECODE="${WAVEAR_FREE_MODEL_BEFORE_DECODE:-1}"
export WAVEAR_TOKENIZER_DTYPE="${WAVEAR_TOKENIZER_DTYPE:-bf16}"
export TEMPORAL_CHUNK="${TEMPORAL_CHUNK:-2}"

cd "${REPO}" || exit 1
mkdir -p "${OUT}/p0_probe" "${OUT}/prior0"
echo "[stage0] repo=${REPO} commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "[stage0] r03 ckpt=${R03_CKPT}"
ls -l "${R03_CKPT}" || echo "[stage0] WARNING: r03 ckpt missing -- set R03_CKPT"
date

# ---- (1) P0-1 probe on VAL (all 13 scales, GT codes) ----------------------
# The prior's (a_k, b_k, s0_k) are fitted on these numbers, so they must come
# from the frozen split's *val* half -- fitting on UVG and then reporting UVG is
# tuning on test (AGENTS 7.5 B).
if [ ! -f "${OUT}/p0_probe/stats.pt" ]; then
  echo "=== (1) P0-1 copy-prior probe on ${VAL_CLIPS} val clips (all scales) ==="
  "${PY}" -u tools/resid_predictor_probe.py \
    --model-args "${ARGS}" \
    --tokenizer-ckpt "${TOK}" --tokenizer-sha256 "${TOK_SHA}" \
    --split-file "${SPLIT}" --split-key val --limit "${VAL_CLIPS}" \
    --frames 17 --k-tx 8 --source-height 720 --source-width 1280 \
    --height 720 --width 1280 --temporal-chunk "${TEMPORAL_CHUNK}" \
    --out "${OUT}/p0_probe" --dump "${OUT}/p0_probe/stats.pt" 2>&1 | tail -40
else
  echo "=== (1) probe already done: ${OUT}/p0_probe/stats.pt ==="
fi

# ---- (2) calibration (CPU, instant) ---------------------------------------
if [ -f "${OUT}/p0_probe/stats.pt" ] && [ ! -f "${OUT}/prior0/ckpt_prior.pth" ]; then
  echo "=== (2) calibrate a_k / b_k / s0 and patch a COPY of the r03 ckpt ==="
  "${PY}" -u tools/calib_resid_prior.py \
    --stats "${OUT}/p0_probe/stats.pt" \
    --ckpt "${R03_CKPT}" --out "${OUT}/prior0/ckpt_prior.pth" \
    --json "${OUT}/prior0/calib.json" --d-bits 32 2>&1 | tail -40
else
  echo "=== (2) calibration skipped (see p0_probe/stats.pt and prior0/) ==="
fi

# ---- (3) zero-training eval ----------------------------------------------
if [ -f "${OUT}/prior0/ckpt_prior.pth" ]; then
  echo "=== (3) zero-training r04 eval (HoneyBee + Beauty, k8/k10) ==="
  REPO="${REPO}" CKPT="${OUT}/prior0/ckpt_prior.pth" TAG=prior0 \
  CLIPS="${CLIPS:-HoneyBee Beauty}" KTX="${KTX:-8 10}" \
  OUT="${OUT}/eval_prior0" FRAMES=17 \
  EXTRA_ARGS="${EXTRA_ARGS:---entropy-coder raw}" \
    bash wavear/pbs/eval_r04_gate.sh 2>&1 | tail -30

  echo
  echo "================ STAGE 0 VERDICT ================"
  "${PY}" - <<PY
import json, os
root = "${OUT}/eval_prior0"
rows = []
for clip in ("HoneyBee", "Beauty"):
    for k in (8, 10):
        path = os.path.join(root, f"{clip}_k{k}", "meta.json")
        if not os.path.exists(path):
            continue
        m = json.load(open(path))
        rows.append((clip, k, m))
        print(f"{clip:10s} k{k:<2d} "
              f"acc_copy_tx={m.get('acc_copy_tx', float('nan')):.3f} "
              f"acc_copy_suffix={m.get('acc_copy_suffix', float('nan')):.3f} "
              f"p_copy={m.get('p_copy', float('nan')):.3f} "
              f"bpp_ideal={m.get('rate_bpp_ideal', float('nan')):.5f} "
              f"bytes={m.get('bitstream_bytes', 0)} "
              f"nominal={m.get('nominal_bpp', float('nan')):.5f}")
print()
print("next: HoneyBee k8 LPIPS vs max(1.25*F, 0.06)  (F = Tokenizer ask (b))")
print("      Beauty   k8 LPIPS <= 0.072 (no regression)")
print("      if both hold -> this ckpt IS the r04 deliverable; the 250-step job")
print("      only has to beat it on moving content (matched bytes, >=3%).")
PY
  "${PY}" -u -m wavear.eval_metrics --root "${OUT}/eval_prior0" 2>&1 | tail -20
else
  echo "=== (3) eval skipped: no calibrated ckpt ==="
fi
date
