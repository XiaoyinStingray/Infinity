#!/bin/bash
# Gate 0 for wavear.eval: the contract test on a random small trunk (no 2B).
# Interactive G121 debug run:
#   ssh G121 bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/on_g121_ar.sh \
#       bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/run_eval_contract.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
PY=${PY:-/opt/conda/bin/python3}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
export WAVEAR_GPU_TESTS=1
cd "${REPO}" || exit 2

echo "[contract] repo=${REPO} py=${PY}"
"${PY}" -m pytest tests/test_eval_contract.py -q 2>&1 | tail -30
exit "${PIPESTATUS[0]}"
