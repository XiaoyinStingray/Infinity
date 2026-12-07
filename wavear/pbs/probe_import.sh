#!/bin/bash
# Which import needs libGL?  Prints the full traceback per module.
set -u
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 - <<'PY'
import traceback
for mod in ("infinity.models", "infinity.models.bsq_vae.vae", "infinity.models.basic"):
    try:
        __import__(mod)
        print("OK  ", mod)
    except Exception:
        print("FAIL", mod)
        traceback.print_exc()
PY
