#!/bin/bash
# AR owner review: run Diffusion's eval contract tests on the GPU.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 -m pytest tests/test_eval_contract.py -q 2>&1 | tail -25
