#!/bin/bash
# T4 λ* calibration (PLAN_MRTC §4): step-0 gradient ratio, then 3 x 500-step
# probes; each probe ends with a bits-only val (k_tx=VAL_K_TX) so the R-D point
# is comparable.  Selection is made on **val** only; test never participates.
#
#   GRAD_RATIO=1 bash wavear/pbs/run_tok_t4_lambda.sh          # ratio only
#   bash wavear/pbs/run_tok_t4_lambda.sh                       # 3 probes
#   CANDIDATES="0.1 0.3 1.0" STEPS=500 bash ...                # override
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"

export FORMAL=0
CANDIDATES=${CANDIDATES:-"0.1 0.3 1.0"}
STEPS=${STEPS:-500}
BASE=${BASE:-${EXP}/tokenizer/t4_v1}

if [ "${GRAD_RATIO:-0}" = "1" ]; then
  echo "=== [lambda] step-0 gradient ratio (lambda*=1)"
  LAMBDA_STAR=1.0 STEPS=1 GRAD_RATIO=1 VAL_EVERY=0 \
    OUT=${BASE}/grad_ratio bash "$(dirname "$0")/run_tok_t4.sh"
  exit 0
fi

for L in ${CANDIDATES}; do
  tag=$(echo "${L}" | tr '.' 'p')
  echo "=== [lambda] probe lambda*=${L} (${STEPS} steps)"
  LAMBDA_STAR="${L}" STEPS="${STEPS}" LAMBDA_PROBE=1 VAL_EVERY=0 \
    OUT="${BASE}/probe_l${tag}" bash "$(dirname "$0")/run_tok_t4.sh" \
    || echo "[lambda] probe ${L} FAILED"
done

echo "=== [lambda] probe summaries (val at the end of each run)"
for f in "${BASE}"/probe_l*/metrics.jsonl; do
  echo "--- $f"
  grep '"val"' "$f" | tail -1
done
