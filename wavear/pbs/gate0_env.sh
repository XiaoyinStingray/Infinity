#!/bin/bash
# Gate 0 step 0: environment probe inside the G121 container (no training).
# Run:  ssh G121 bash /ghome/zhaojy/tools/on_g121.sh bash <this file>
set -u
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"

PY=/opt/conda/bin/python3
echo "== interpreter =="
${PY} -V || exit 1
${PY} -c "
import torch, sys
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())
try:
    import timm; print('timm', timm.__version__)
except Exception as exc: print('timm MISSING', exc)
try:
    from torch.nn.attention.flex_attention import flex_attention; print('flex_attention OK')
except Exception as exc: print('flex_attention MISSING', exc)
try:
    import flash_attn; print('flash_attn', flash_attn.__version__)
except Exception as exc: print('flash_attn MISSING', exc)
try:
    import pytest; print('pytest', pytest.__version__)
except Exception as exc: print('pytest MISSING', exc)
try:
    import cv2; print('cv2', cv2.__version__)
except Exception as exc: print('cv2 MISSING', exc)
try:
    import PIL; print('PIL', PIL.__version__)
except Exception as exc: print('PIL MISSING', exc)
"
echo "== git =="
git log --oneline -2 2>/dev/null
echo "== import wavear =="
${PY} -c "import wavear; print('exports', len(wavear.__all__))" || exit 1
echo "== dry-run =="
${PY} -m wavear.g121_check --dry-run --pn 0.06M || exit 1
