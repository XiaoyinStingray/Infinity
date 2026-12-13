#!/bin/bash
# Gate 1 on the real card: 2 optimizer steps, then decide whether the 120 h run
# may start.  Exits non-zero on anything that would waste the long slot.
#
# Why 2 steps and not 1: the first step's backward is where the peak lives, and
# step 0 also runs the lambda calibration; step 1 proves the loop repeats.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
OUT="${OUT:-$EXP/ar/v1_720p_r04_preflight}"
LOG="${OUT}/preflight.log"
mkdir -p "${OUT}"

export NPROC=1
export FRAMES=17
export STEPS=2
export MILESTONES=2
export VAL_EVERY=0
export VAL_CLIPS=0
export VAL_DECODE_CLIPS=0
export MAX_MINUTES=120
export REF_JITTER=0.05
export RESIDUAL_INPUT=1
export RESID_PRIOR=1
export PER_TOKEN_GATE=0
export RESID_STREAMS="${RESID_STREAMS:-3}"
export LR_RESID=1e-3
export PRIOR_LR=0
export LAMBDA_TEMPORAL=0.025
export WARM_START="${WARM_START:-$EXP/ar/v1_720p_r04_s/prior0/ckpt_prior.pth}"
export TOKENIZER_SHA="${TOKENIZER_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
export MEM_DEBUG=1
export CAMPAIGN="${CAMPAIGN:-v1_720p_r04}"
export RUN="${RUN:-preflight}"
export EXP="${EXP}"

cd "${REPO}" || exit 1
bash "${REPO}/wavear/pbs/run_r04.sh" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
echo "[preflight] run exit=${rc}"

peak=$(grep -o 'peak=[0-9.]*' "${LOG}" | tail -1 | cut -d= -f2)
res=$(grep -o 'reserved=[0-9.]*' "${LOG}" | tail -1 | cut -d= -f2)
alloc=$(grep -o 's1 forward: alloc=[0-9.]*' "${LOG}" | tail -1 | cut -d= -f2)
echo "[preflight] peak_alloc=${peak:-?} GiB peak_reserved=${res:-?} GiB"
echo "[preflight] new-param report: $(grep -o 'missing=\[[^]]*\] unexpected=\[[^]]*\]' "${LOG}" | tail -1)"

fail=""
[ "${rc}" -ne 0 ] && fail="${fail} train-exit"
grep -q "resid_prior from ckpt" "${LOG}" || fail="${fail} prior-not-loaded"
grep -qi "non-finite" "${LOG}" && fail="${fail} non-finite-loss"
grep -q "unexpected=\[.*[^ ]" "${LOG}" && fail="${fail} unexpected-keys"
if [ -n "${peak}" ]; then
  # r03 peaked at 75.6 GiB allocated / 79.15 reserved on an 80 GiB card; leave
  # 1 GiB of slack so the long run does not die on allocator fragmentation.
  ok=$(awk -v p="${peak}" 'BEGIN{print (p < 79.0) ? 1 : 0}')
  [ "${ok}" -eq 1 ] || fail="${fail} peak-too-high(${peak}GiB)"
else
  fail="${fail} no-peak-line"
fi

if [ -n "${fail}" ]; then
  echo "[preflight] FAIL:${fail}  -> do NOT start the 120 h run"
  exit 1
fi
echo "[preflight] OK: peak ${peak} GiB, 2 steps finite, prior loaded"
exit 0
