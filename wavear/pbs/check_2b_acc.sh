#!/bin/bash
# Is the frozen 2B sane on real progvc720 data?  Prints per-scale bit accuracy
# of one real I frame.  Also proves the checkpoint keys now match (the loader
# raises otherwise).
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -u -m wavear.g121_check \
  --step acc --pn "${PN:-0.25M}" --frames 8 \
  --model-args-file "${REPO}/wavear/pbs/model_args_2b.json" 2>&1 | tail -25
