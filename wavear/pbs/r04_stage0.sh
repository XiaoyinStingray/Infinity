#!/bin/bash
# r04 STAGE 0 -- the numbers that decide whether r04 can solve the problem,
# all on ONE GPU, no training:
#
#   (1) P0-1 probe   : per-scale acc of "copy the previous frame's code" (val!)
#   (2) calibration  : fit (a_k, b_k) on val, two gains for the suffix
#                      (suffix_gain 4 = "argmax = copy", 1 = code-length optimum)
#   (3) eval         : zero-training r04 on UVG, HoneyBee + Beauty
#
# How to read the output (see docs/groups/ar/R04_IMPL.md 4.3):
#   * probe: fine-scale acc_ref >= 0.97 -> rate can collapse; 0.85-0.97 ->
#     quality only; < 0.85 or any scale < 0.5 -> code-domain bug, stop.
#   * eval acc_ref_tx  = how accurate the reference is  (== P0-1, sanity check)
#     eval acc_copy_tx = whether the model *chose* copy  (prior strength)
#     eval p_copy      = mean probability on the reference bit
#   * HoneyBee k8 LPIPS: compare with 0.2644 (r03) and with the copy floor F
#     (Tokenizer ask (b)); Beauty k8 <= 0.072 = no regression.
#   * the two calibrated ckpts differ ONLY in s0_suffix: if HoneyBee LPIPS barely
#     moves with gain 4, the suffix prior is not reaching the argmax, and the
#     "residual mechanism does not work" reading would be wrong.
#
# Nothing here writes into the r03 run directory, and nothing pulls the training
# tree: run it from a clone/worktree of the r04 branch so the job that is still
# training r03 keeps the code it started with.
set -u
set -o pipefail

REPO="${REPO:-/ghome/zhaojy/tasks/Infinity-r04}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
UVG="${UVG:-/gdata1/zhaojy/datasets/test/UVG}"
PY="${PY:-/opt/conda/bin/python}"
OUT="${OUT:-$EXP/ar/v1_720p_r04}"
TOK="${TOK:-$EXP/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
TOK_SHA="${TOK_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
# calibration clips come from the frozen split's *val* half (never UVG = test)
SPLIT="${SPLIT:-$EXP/progvc720_split.json}"
VAL_CLIPS="${VAL_CLIPS:-16}"
# ckpt250 on purpose: every r04 gate is written against the *ckpt250* table
# (Beauty k8 0.0698 / Bosphorus 0.2190 / HoneyBee 0.2644), so using 500 would
# move the denominator.  ckpt500's rate_bpp_ideal is also slightly worse on
# Beauty (0.04437 vs 0.04281), so 250 is both the reference and the better base.
R03_CKPT="${R03_CKPT:-$EXP/ar/v1_720p_r03/r01/ckpt_step250.pth}"
ARGS="${ARGS:-$REPO/wavear/pbs/model_args_2b.json}"
# real bytes need the arithmetic coder; it encodes after the model loads, so it
# wants an 80 GiB card.  Off by default: rate_bpp_ideal is the comparable number.
AC_POINT="${AC_POINT:-0}"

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
mkdir -p "${OUT}/p0_probe" "${OUT}/prior0" "${OUT}/prior0_g1"
echo "[stage0] repo=${REPO} commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "[stage0] r03 ckpt=${R03_CKPT}  ac_point=${AC_POINT}"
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
calibrate () {  # $1 = suffix_gain, $2 = out dir
  local gain="$1" dir="$2"
  [ -f "${dir}/ckpt_prior.pth" ] && { echo "=== (2) ${dir} already calibrated ==="; return; }
  echo "=== (2) calibrate (suffix_gain=${gain}) -> ${dir} ==="
  "${PY}" -u tools/calib_resid_prior.py \
    --stats "${OUT}/p0_probe/stats.pt" \
    --ckpt "${R03_CKPT}" --out "${dir}/ckpt_prior.pth" \
    --json "${dir}/calib.json" --d-bits 32 --suffix-gain "${gain}" 2>&1 | tail -40
}
if [ -f "${OUT}/p0_probe/stats.pt" ]; then
  calibrate 4 "${OUT}/prior0"
  calibrate 1 "${OUT}/prior0_g1"
else
  echo "=== (2) skipped: no probe stats ==="
fi

# ---- (3) zero-training eval ----------------------------------------------
run_eval () {  # $1 = ckpt dir, $2 = tag, $3 = clips, $4 = k list
  [ -f "$1/ckpt_prior.pth" ] || { echo "=== (3) $2 skipped: no ckpt ==="; return; }
  echo "=== (3) eval $2: clips=$3 k=$4 ==="
  REPO="${REPO}" CKPT="$1/ckpt_prior.pth" TAG="$2" \
  CLIPS="$3" KTX="$4" OUT="${OUT}/eval_$2" FRAMES=17 \
  EXTRA_ARGS="${EXTRA_ARGS:---entropy-coder raw}" \
    bash wavear/pbs/eval_r04_gate.sh 2>&1 | tail -20
  "${PY}" -u -m wavear.eval_metrics --root "${OUT}/eval_$2" 2>&1 | tail -8
}

# (2.5) the decision number: does the val-fit gate transfer to the test clips?
UVG_STATS="${UVG_STATS:-${OUT}/p0_probe/from_cells_uvg/stats.pt}"
if [ -f "${UVG_STATS}" ] && [ -f "${OUT}/p0_probe/stats.pt" ]; then
  echo "=== (2.5) copy-prior transfer: fit on val, measure on UVG ==="
  "${PY}" -u tools/check_prior_transfer.py     --fit "${OUT}/p0_probe/stats.pt" --name-fit val     --eval "${UVG_STATS}" --name-eval uvg 2>&1 | tail -20 || true
else
  echo "=== (2.5) skipped: need both stats files ==="
fi

run_eval "${OUT}/prior0" prior0 "HoneyBee Beauty" "8 10"
run_eval "${OUT}/prior0_g1" prior0_g1 "HoneyBee" "8"

if [ "${AC_POINT}" != "0" ] && [ -f "${OUT}/prior0/ckpt_prior.pth" ]; then
  echo "=== (3b) AC point: HoneyBee k8 with real bytes (needs an 80 GiB card) ==="
  REPO="${REPO}" CKPT="${OUT}/prior0/ckpt_prior.pth" TAG=prior0_ac \
  CLIPS="HoneyBee" KTX="8" OUT="${OUT}/eval_prior0_ac" FRAMES=17 \
  EXTRA_ARGS="--entropy-coder ac" \
    bash wavear/pbs/eval_r04_gate.sh 2>&1 | tail -20 || true
  "${PY}" -u -m wavear.eval_metrics --root "${OUT}/eval_prior0_ac" 2>&1 | tail -8
fi

echo
echo "================ STAGE 0 VERDICT ================"
"${PY}" - <<PY
import json, os
for tag in ("prior0", "prior0_g1"):
    root = os.path.join("${OUT}", f"eval_{tag}")
    for clip in ("HoneyBee", "Beauty"):
        for k in (8, 10):
            path = os.path.join(root, f"{clip}_k{k}", "meta.json")
            if not os.path.exists(path):
                continue
            m = json.load(open(path))
            mets = os.path.join(root, f"{clip}_k{k}", "metrics_eval.json")
            s = json.load(open(mets)) if os.path.exists(mets) else {}
            print(
                f"{tag:10s} {clip:9s} k{k:<2d} "
                f"lpips={s.get('lpips', float('nan')):.4f} "
                f"t_lpips={s.get('t_lpips', float('nan')):.4f} "
                f"copy_prev={s.get('copy_prev_lpips', float('nan')):.4f} "
                f"acc_ref_tx={m.get('acc_ref_tx', float('nan')):.3f} "
                f"acc_copy_tx={m.get('acc_copy_tx', float('nan')):.3f} "
                f"acc_copy_suffix={m.get('acc_copy_suffix', float('nan')):.3f} "
                f"p_copy={m.get('p_copy', float('nan')):.3f} "
                f"bpp_ideal={m.get('rate_bpp_ideal', float('nan')):.5f} "
                f"bytes={m.get('bitstream_bytes', 0)}"
            )
print()
print("r03 ckpt250 reference: HoneyBee k8 LPIPS 0.2644 / Beauty k8 0.0698")
print("gate: HoneyBee k8 <= max(1.25*F, 0.06); Beauty k8 <= 0.072; Beauty k10 <= 0.046")
print("if prior0 and prior0_g1 have the same HoneyBee LPIPS, the suffix gain is")
print("not reaching the argmax -- do NOT read that as 'the residual mechanism failed'.")
PY
date
