#!/bin/bash
# T3.5 stage 2 (one queue slot): official gates on the 1000-step ckpt, then
# continue training from it with a heavier static weight.
#
#   1) gates_1000: chunk pre-flight + t1 (bit-identity) + UVG static + val
#   2) resume ckpt_step1000 -> 1500 steps, w_static 0.4 / w_prev 0.1
#
# A gate failure is reported but does not stop the continuation (the owner
# already chose continuation); a *regression* shows up at the 1250 gate and the
# job can be killed then.
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"

CKPT=${CKPT:?set CKPT=<ckpt_step1000.pth>}
GATES=${GATES:-$(dirname "${CKPT}")/gates_1000}
OUT=${OUT:-$(dirname "${CKPT}")/../r02}
STEPS2=${STEPS2:-1500}
W_STATIC2=${W_STATIC2:-0.4}
W_PREV2=${W_PREV2:-0.1}
mkdir -p "${GATES}" "${OUT}"

echo "=== [stage2] gates on ${CKPT}"
( CKPT="${CKPT}" OUT="${GATES}" COUNT="${COUNT:-8}" FRAMES="${FRAMES:-8}" \
  bash "$(dirname "$0")/run_tok_t35_gates.sh" ) || echo "[stage2] gates FAILED"

echo "=== [stage2] continue training -> ${STEPS2} steps (w_static=${W_STATIC2})"
( STEPS="${STEPS2}" RESUME="${CKPT}" OUT="${OUT}" \
  W_STATIC="${W_STATIC2}" W_PREV="${W_PREV2}" \
  MAX_MINUTES="${MAX_MINUTES:-600}" GATE_EVERY="${GATE_EVERY:-250}" \
  bash "$(dirname "$0")/run_tok_t35_repair.sh" ) || echo "[stage2] continuation FAILED"

echo "=== [stage2] final gate (resumed best ckpt)"
LAST=$(ls -1 "${OUT}"/ckpt_step*.pth 2>/dev/null | sort -V | tail -1)
if [ -n "${LAST}" ]; then
  ( CKPT="${LAST}" OUT="${OUT}/gates_final" COUNT="${COUNT:-8}" \
    bash "$(dirname "$0")/run_tok_t35_gates.sh" ) || echo "[stage2] final gates FAILED"
fi
