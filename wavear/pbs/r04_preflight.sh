#!/bin/bash
# Gate 1 as a *ladder*, not a yes/no: 2 optimizer steps at each M1 width until
# one fits, then write the winner where the 120 h pbs reads it at start-up.
#
# Measured: RESID_STREAMS=3 peaked at 78.0 GiB and died in the adapter einsum
# ("tried to allocate 124 MiB", 75.32 allocated + 3.21 reserved-but-unallocated
# on a 79.15 GiB card).  r03's own peak was 75.6, so M1 costs ~2.4 GiB and the
# only honest way to pick a width is to try it.
#
# Ladder: 3 = [ref_s, ref_l, corr] | 2 = [ref_s, corr] | 1 = [ref_s]
#         0 = M1 off entirely (M2 stays: it is frozen and costs nothing)
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
OUT="${OUT:-$EXP/ar/v1_720p_r04_preflight}"
mkdir -p "${OUT}"

export FRAMES=17
export STEPS=2
export MILESTONES=999999        # no 6.7 GB checkpoint per attempt
export VAL_EVERY=0
export VAL_CLIPS=0
export VAL_DECODE_CLIPS=0
export MAX_MINUTES=60
export REF_JITTER=0.05
export RESID_PRIOR=1
export PER_TOKEN_GATE=0
export LR_RESID=1e-3
export PRIOR_LR=0
export LAMBDA_TEMPORAL=0.025
export WARM_START="${WARM_START:-$EXP/ar/v1_720p_r04_s/prior0/ckpt_prior.pth}"
export TOKENIZER_SHA="${TOKENIZER_SHA:-9d82e6f343911a3dc7d820e3f54317eb5ed9fecf351a359a5b7e64a26ec62c52}"
export MEM_DEBUG=1
export CAMPAIGN="${CAMPAIGN:-v1_720p_r04}"
export NPROC=1

cd "${REPO}" || exit 1
echo "[gate1] host=$(hostname) r03 reference peak: 75.6 GiB alloc / 79.15 reserved"; date
free -g | head -3

try () {  # $1 = streams (0 = M1 off)
  local s="$1" log="${OUT}/preflight_s${s}.log"
  export RESID_STREAMS="${s}"
  if [ "${s}" = "0" ]; then export RESIDUAL_INPUT=0; else export RESIDUAL_INPUT=1; fi
  export RUN="preflight_s${s}"
  echo "=== [gate1] attempt: RESID_STREAMS=${s} (M1 $([ "${s}" = 0 ] && echo off || echo on)) ==="
  bash "${REPO}/wavear/pbs/run_r04.sh" 2>&1 | tee "${log}"
  local rc=${PIPESTATUS[0]}
  local peak res
  peak=$(grep -o 'peak=[0-9.]*' "${log}" | tail -1 | cut -d= -f2)
  res=$(grep -o 'reserved=[0-9.]*' "${log}" | tail -1 | cut -d= -f2)
  echo "[gate1] s${s}: exit=${rc} peak_alloc=${peak:-?} reserved=${res:-?}"

  local fail=""
  [ "${rc}" -eq 0 ] || fail="${fail} train-exit(${rc})"
  grep -q "resid_prior from ckpt" "${log}" || fail="${fail} prior-not-loaded"
  grep -qi "non-finite" "${log}" && fail="${fail} non-finite-loss"
  grep -q "unexpected=\[[^]]" "${log}" && fail="${fail} unexpected-keys"
  grep -qi "out of memory" "${log}" && fail="${fail} oom"
  if [ -n "${peak}" ]; then
    # r03 lived at 75.6; leave ~1.5 GiB so the 1000-step run does not die on
    # fragmentation three days in.
    [ "$(awk -v p="${peak}" 'BEGIN{print (p < 77.7) ? 1 : 0}')" -eq 1 ] \
      || fail="${fail} peak-too-high(${peak})"
  else
    fail="${fail} no-peak-line"
  fi

  if [ -n "${fail}" ]; then
    echo "[gate1] s${s} REJECTED:${fail}"
    return 1
  fi
  echo "${s}" > "${OUT}/chosen_streams"
  echo "[gate1] s${s} ACCEPTED: peak ${peak} GiB -> ${OUT}/chosen_streams"
  return 0
}

for s in 3 2 1 0; do
  if try "${s}"; then
    echo "[gate1] PASS with RESID_STREAMS=${s}"
    date
    exit 0
  fi
done
echo "[gate1] FAIL: no width fits -- do NOT start the 120 h run"
date
exit 1
