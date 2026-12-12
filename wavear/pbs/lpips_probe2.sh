#!/bin/bash
set -u
REPO=/ghome/zhaojy/tasks/InfinityEval
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
/opt/conda/bin/python - <<'PY'
import glob, os, sys
print("venv:", glob.glob("/gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages"))
import wavear.eval_metrics as m
print("sys.path[0]:", sys.path[0])
import lpips
print("lpips:", getattr(lpips, "__file__", "?"))
from wavear.tok_metrics import Perceptual
print("Perceptual ok")
PY
