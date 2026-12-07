#!/bin/bash
# Diagnostics on one dedicated 4090D: T1 rate ladder (50 val clips) then T2 5k.
# T1: 200-clip full-scale baseline already exists (t1_baseline_v1/r01); this is
#     the k_tx curve on a 50-clip subset.
# T2: 5,000 train clips adjacent-frame redundancy (the 500-clip run is r01).
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"

T1="${EXP}/tokenizer/t1_ladder_v1/r01"
T2="${EXP}/tokenizer/t2_jitter_v1/r02"
mkdir -p "${T1}" "${T2}"

echo "[diag] T1 rate ladder -> ${T1}"
"${PY}" tools/tok_t1_ladder.py --vae "${VAE}" --split "${SPLIT}" \
  --split-key val --max-clips "${T1_CLIPS:-50}" --frames 33 --start 0 \
  --k-tx 1,3,5,7,9,11,13 --lpips --dists \
  --out "${T1}/ladder.json" --csv "${T1}/ladder.csv" > "${T1}/run.log" 2>&1
echo "[diag] T1 exit=$? $(tail -1 "${T1}/run.log" 2>/dev/null)"

echo "[diag] T2 jitter 5k -> ${T2}"
"${PY}" tools/tok_t2_jitter.py --vae "${VAE}" --split "${SPLIT}" \
  --split-key train --max-clips "${T2_CLIPS:-5000}" --frames 33 \
  --start-mode random --seed 0 --save-every 200 \
  --out "${T2}/jitter.json" > "${T2}/run.log" 2>&1
echo "[diag] T2 exit=$? $(tail -1 "${T2}/run.log" 2>/dev/null)"
