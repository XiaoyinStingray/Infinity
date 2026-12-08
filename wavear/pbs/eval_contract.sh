#!/bin/bash
# AR owner review: run Diffusion's eval contract tests on the GPU.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export WAVEAR_GPU_TESTS=1
export WAVEAR_VAE="${WAVEAR_VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}"
/opt/conda/bin/python3 -m pytest tests/test_eval_contract.py -q 2>&1 | tail -25
