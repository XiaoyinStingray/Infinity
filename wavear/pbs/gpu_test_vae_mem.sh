#!/bin/bash
# GPU equivalence of the chunked GroupNorm (WAVEAR_GROUPNORM_CHUNK).  Small
# allocations only -- runs on a shared 24 GiB card.
set -u
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityEval}"
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export WAVEAR_GPU_TESTS=1
exec /opt/conda/bin/python -m pytest tests/test_vae_mem.py -q
