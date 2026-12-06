#!/bin/bash
# P0 guard: a 129-frame single-GOP clip has refs at dt=128; the adapter must be
# built with max_dt >= plan.etime_size.  No data needed (synthetic codes).
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -u -m wavear.g121_check \
  --step longclip --random --pn "${PN:-0.06M}" --frames "${NF:-129}" \
  --model-args-file "${REPO}/wavear/pbs/model_args_vae_only.json"
