#!/bin/bash
# One queue slot, no crash-then-requeue cycle.
#
#   1. take the shared lock (only one formal r04 training may run)
#   2. run the width ladder *in this allocation* (2 steps at each M1 width)
#   3. run the full 1000-step training with the widest width that fit
#
# If the ladder cannot fit anything, this exits non-zero and the slot is
# released early -- but nothing has to be resubmitted to find that out, and a
# fit width means the long run continues without another queue wait.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
BASE="${BASE:-$EXP/ar/v1_720p_r04}"
export REPO EXP

LOCK="${BASE}/.training_lock"
mkdir -p "${BASE}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "[boot] another r04 training holds ${LOCK} -- exiting"
  exit 0
fi
trap 'rmdir "${LOCK}" 2>/dev/null' EXIT
echo "[boot] lock taken ${LOCK}  host=$(hostname)"; date

# ---- 1. width ladder ------------------------------------------------------
export OUT="${BASE}/preflight"
if ! bash "${REPO}/wavear/pbs/r04_preflight.sh" > "${BASE}/boot_preflight.log" 2>&1; then
  echo "[boot] ladder FAILED (no width fits) -- see ${BASE}/boot_preflight.log"
  tail -30 "${BASE}/boot_preflight.log"
  exit 1
fi
tail -8 "${BASE}/boot_preflight.log"

CHOSEN=$(cat "${BASE}/preflight/chosen_streams" 2>/dev/null || echo 3)
if [ "${CHOSEN}" = "0" ]; then
  export RESIDUAL_INPUT=0 RESID_STREAMS=1
  echo "[boot] M1 disabled (Gate 1 chose 0) -- M2 stays active"
else
  export RESIDUAL_INPUT=1 RESID_STREAMS="${CHOSEN}"
  echo "[boot] M1 at RESID_STREAMS=${CHOSEN}"
fi
free -g | head -3

# ---- 2. the real run ------------------------------------------------------
echo "[boot] starting the formal run: RUN=${RUN:-r01} STEPS=${STEPS:-1000}"; date
bash "${REPO}/wavear/pbs/run_r04.sh"
rc=$?
echo "[boot] formal run exit=${rc}"; date
exit "${rc}"
