#!/bin/bash
set -u
/opt/conda/bin/python - <<'PY'
import glob, os, sys
print("candidates:", glob.glob("/gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages"))
for site in glob.glob("/gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages"):
    print(" has lpips:", os.path.isdir(os.path.join(site, "lpips")),
          "weights:", os.path.isdir(os.path.join(site, "lpips", "weights")))
    sys.path.insert(0, site)
import lpips
print("lpips file:", getattr(lpips, "__file__", "?"))
print("lpips ver:", getattr(lpips, "__version__", "?"))
try:
    net = lpips.LPIPS(net="alex")
    print("built ok")
except Exception as e:
    print("build failed:", type(e).__name__, e)
PY
