#!/bin/bash
# Gate 1 (G121, interactive): the real 2B checkpoint, 1 frame, 16:9.
# Level 1: assembled input vs the stock three-line path (must be bit-identical).
# Level 2: logits vs Infinity.forward (same x, so differences point at
#          block kwargs / mask / RoPE, not at the assembly).
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
/opt/conda/bin/python3 -u -m wavear.g121_check \
  --step iframe --pn "${PN:-0.06M}" \
  --model-args-file "${REPO}/wavear/pbs/model_args_2b.json" 2>&1 | \
  grep -vE "^(  |\[Loading|\[create|\[you|\[constructor|\[the|==)" | tail -30
