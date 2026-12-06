#!/bin/bash
# Gate 0 (AGENTS §7.1): single-batch overfit, loss MUST go down.
# Only the head + the new parameters are trainable: the trunk stays frozen, so
# this proves the gradient path x -> blocks -> head and through the adapter.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
PY=/opt/conda/bin/python3
VAE_ARGS="${REPO}/wavear/pbs/model_args_vae_only.json"
FRAMES="${FRAMES:-/gdata/public/vimeo_train_33/10000}"
STEPS="${STEPS:-40}"
RUN="${RUN:-/gdata1/zhaojy/exp/ProjectInfinity/$(date +%Y%m%d_%H%M%S)_gate0_overfit}"

mkdir -p "${RUN}"
echo "frames=${FRAMES} steps=${STEPS} run=${RUN}" | tee "${RUN}/env.txt"

"${PY}" -u -m wavear.train \
  --random --model-type "${MODEL_TYPE:-infinity_layer12_po2}" \
  --pn 0.06M --frames 3 --window 2 --fixed-start 0 \
  --steps "${STEPS}" --lr "${LR:-1e-3}" --k-tx 2 \
  --train-head \
  --frames-dir "${FRAMES}" \
  --out "${RUN}" \
  --model-args-file "${VAE_ARGS}" 2>&1 | grep -E '"loss"|\[train\]|Error|Traceback' | tee -a "${RUN}/gate0_overfit.log"

"${PY}" - "${RUN}/metrics.jsonl" <<'PY'
import json, sys
rows = [json.loads(line)["loss"] for line in open(sys.argv[1])]
if len(rows) < 10:
    print(f"[gate0] FAIL: only {len(rows)} steps"); sys.exit(1)
first, last = sum(rows[:5]) / 5, sum(rows[-5:]) / 5
print(f"[gate0] loss first5={first:.4f} last5={last:.4f} min={min(rows):.4f}")
ok = last < first - 0.02
print("[gate0] PASS: loss dropped" if ok else "[gate0] FAIL: loss did not drop")
sys.exit(0 if ok else 1)
PY
