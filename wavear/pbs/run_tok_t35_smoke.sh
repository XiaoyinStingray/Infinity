#!/bin/bash
# T3.5 smoke on a **24 GiB** card (1:e): 3 steps at W=2, no LPIPS, then the
# T=1 bit-identity check against T3-20k on 2 val clips.  This is a debug run,
# not a result: it exists to prove the freeze/hook/variant path on the real VAE.
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

SALT=${SALT:-$(date +%Y%m%d%H%M%S)}
CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-${EXP}/tokenizer/_debug/t35_smoke_${SALT}}
EVAL_OUT=${EVAL_OUT:-${EXP}/tokenizer/_debug/t35_smoke_${SALT}/t1.json}

echo "=== [t35-smoke] 3 steps at W=2 (no LPIPS)"
( STEPS=3 WINDOW=2 PERC=0 LAMBDA_TEACHER=0 GATE_EVERY=0 GATE_CLIPS=0 \
  MAX_MINUTES=15 CKPT="${CKPT}" OUT="${OUT}" \
  bash "$(dirname "$0")/run_tok_t35_repair.sh" ) || echo "[t35-smoke] train FAILED"

echo "=== [t35-smoke] T=1 bit-identity (candidate step3 vs T3-20k, 2 clips)"
( "${PY}" tools/tok_t35_eval.py --mode t1 \
    --vae "${VAE}" \
    --ckpt "${OUT}/ckpt_step3.pth" \
    --baseline-ckpt "${CKPT}" \
    --split "${SPLIT}" --count 2 --out "${EVAL_OUT}" ) || echo "[t35-smoke] t1 FAILED"

echo "=== [t35-smoke] summary"
tail -3 "${OUT}/metrics.jsonl" 2>/dev/null || echo "(no metrics)"
"${PY}" - <<PY 2>/dev/null || true
import json
p = "${EVAL_OUT}"
d = json.load(open(p))
print({k: d[k] for k in ("clips", "max_bit_flip_frac", "max_abs_pixel", "bit_identical")})
PY
