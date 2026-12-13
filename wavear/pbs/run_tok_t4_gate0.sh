#!/bin/bash
# T4 Gate-0 (AGENTS 7.1): code correctness + the formal-config memory probe.
#
#   1) ctx=1, 3 steps, small random AR  -> loss/rate/grad/freeze must be finite
#      and the encoder must be the only thing that moves.
#   2) ctx=3, 1 step, real 2B trunk (adapters uninitialised) -> peak memory of
#      the formal recipe; if it does not fit 80 GiB the plan falls back to ctx=2.
#
# Neither run is a result: 1c0 is a random tree and 2 is a single step.  Their
# logs stay in exp/tokenizer/_debug/.
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"

export FORMAL=0 PERC=0 TEMPORAL_PERC=0 VAL_EVERY=0 LAMBDA_STAR=0.1
# debug outputs are disposable: never let a previous attempt's train.log block a
# re-run (that cost one round-trip already)
SALT=${SALT:-$(date +%Y%m%d%H%M%S)}

echo "=== [gate0] 1) code check: ctx=1, 3 steps, random small AR"
( export CTX=1 STEPS=3 AR_RANDOM_INIT=1 MODEL_TYPE=infinity_layer12_po2
  export OUT=${EXP}/tokenizer/_debug/t4_gate0_${SALT}_ctx1
  bash "$(dirname "$0")/run_tok_t4.sh" ) || echo "[gate0] ctx=1 run FAILED"

echo "=== [gate0] 2) memory probe: ctx=3, 1 step, real 2B trunk"
( export CTX=3 STEPS=1 AR_BASE_ONLY=1
  export OUT=${EXP}/tokenizer/_debug/t4_gate0_${SALT}_ctx3
  bash "$(dirname "$0")/run_tok_t4.sh" ) || echo "[gate0] ctx=3 probe FAILED"

echo "=== [gate0] summary"
for d in "${EXP}/tokenizer/_debug/t4_gate0_${SALT}_ctx1" "${EXP}/tokenizer/_debug/t4_gate0_${SALT}_ctx3"; do
  echo "--- $d"
  tail -3 "$d/metrics.jsonl" 2>/dev/null || echo "(no metrics)"
done
