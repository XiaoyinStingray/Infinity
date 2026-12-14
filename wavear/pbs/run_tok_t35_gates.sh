#!/bin/bash
# T3.5 gates for one milestone checkpoint (PLAN_T35 §5):
#   t1     -> bit-identity vs T3-20k (gate: flip 0 / max|Δpixel| 0)
#   static -> duplicated-frame-0 codes drift (gate: to_frame0_mean < 0.01)
#   val    -> paired T=8 decode from bits, candidate - baseline deltas
# Usage: CKPT=<ckpt_stepN.pth> [COUNT=8] bash wavear/pbs/run_tok_t35_gates.sh
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:?set CKPT=<candidate package>}
BASE=${BASE:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-$(dirname "${CKPT}")/gates}
COUNT=${COUNT:-8}
FRAMES=${FRAMES:-8}
mkdir -p "${OUT}"

run() {
  local mode=$1
  echo "=== [gates] ${mode}"
  "${PY}" tools/tok_t35_eval.py --mode "${mode}" \
    --vae "${VAE}" --ckpt "${CKPT}" --baseline-ckpt "${BASE}" \
    --split "${SPLIT}" --count "${COUNT}" --frames "${FRAMES}" \
    --test-root "${TEST_ROOT:-/gdata1/zhaojy/datasets/test}" \
    --out "${OUT}/${mode}.json" || echo "[gates] ${mode} FAILED"
}

# H1 pre-flight lives here too: it needs the same 17-frame decode budget, and
# running it next to the gates costs no extra queue slot.
echo "=== [gates] chunk pre-flight"
"${PY}" tools/tok_t35_repair.py --vae "${VAE}" --ckpt "${CKPT}" --split "${SPLIT}"   --out "${OUT}/chunk_check.json" --chunk-check || echo "[gates] chunk pre-flight FAILED"

run t1
run static
run val

echo "=== [gates] summary"
"${PY}" - <<PY || true
import json, pathlib
for mode in ("t1", "static", "val"):
    p = pathlib.Path("${OUT}") / f"{mode}.json"
    if not p.exists():
        print(mode, "missing")
        continue
    d = json.loads(p.read_text())
    print(mode, json.dumps(d.get("summary", d), sort_keys=True))
chunk = pathlib.Path("${OUT}") / "chunk_check.json"
if chunk.exists():
    d = json.loads(chunk.read_text())
    print("chunk", "max_abs_diff", d.get("max_abs_diff"))
PY
