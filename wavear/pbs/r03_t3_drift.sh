#!/bin/bash
# T3 pin diagnostics on G121 (PLAN_r03 §2.5): T=1 drift + I-frame zero-shot.
#
# With the real package:
#   env T3_CKPT=/gdata1/.../tokenizer/t3_v1/r07/ckpt_step20000.pth bash r03_t3_drift.sh
# Before it lands, the same script can be smoke-tested with a self-built package
# (2D weights in the last temporal slice -> drift must be ~0):
#   env T3_FAKE=1 bash r03_t3_drift.sh
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityR03}"
export PYTHONPATH="${REPO}:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
cd "${REPO}" || exit 1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}"

EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
VAE="${VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}"
T3_CKPT="${T3_CKPT-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}"
T3_FAKE="${T3_FAKE:-0}"
CLIPS="${CLIPS:-8}"
OUT="${OUT:-${EXP}/ar/_debug/t3_drift.json}"
FAKE_PKG="${FAKE_PKG:-${EXP}/ar/_debug/t3_fake_package.pth}"

ARGS=(
  --vae-path "${VAE}"
  --split "${EXP}/progvc720_split.json"
  --ffmpeg /gdata1/zhaojy/tools/ffmpeg/ffmpeg
  --clips "${CLIPS}"
  --height 720 --width 1280
  --out "${OUT}"
)
if [ "${T3_FAKE}" != "0" ]; then
  ARGS+=(--build-fake-ckpt "${FAKE_PKG}")
else
  ARGS+=(--t3-ckpt "${T3_CKPT}")
fi

/opt/conda/bin/python -u -m wavear.t3_drift "${ARGS[@]}"
