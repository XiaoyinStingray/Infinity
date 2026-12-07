# Shared paths for the tokenizer scripts (source this, do not execute it).
# Start scripts set HOME / TORCH_EXTENSIONS_DIR (AGENTS §6, CLUSTER §3.1).
# The repo root is resolved from this file, so it works for both
# /ghome/zhaojy/tasks/Infinity and any renamed checkout; override with REPO=.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}

if [ ! -f "${REPO}/wavear/tok_train.py" ]; then
  echo "[tok] REPO=${REPO} does not look like the project repo" >&2
  exit 2
fi

VAE=${VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}
SPLIT=${SPLIT:-${EXP}/progvc720_split.json}
FFMPEG=${FFMPEG:-/gdata1/zhaojy/tools/ffmpeg/ffmpeg}
# LPIPS 0.1.4 + DISTS_pytorch + pretrained backbones live in this venv
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
if [ ! -x "${PY}" ]; then
  echo "[tok] PY=${PY} is not executable; set PY=..." >&2
  exit 2
fi

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${TORCH_EXTENSIONS_DIR}" || true

cd "${REPO}"
