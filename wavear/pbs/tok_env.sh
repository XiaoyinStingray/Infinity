# Shared paths for the tokenizer scripts (source this, do not execute it).
# Start scripts set HOME / TORCH_EXTENSIONS_DIR (AGENTS §6, CLUSTER §3.1).

REPO=${REPO:-/ghome/zhaojy/tasks/Infinity}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}

VAE=${VAE:-/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth}
SPLIT=${SPLIT:-${EXP}/progvc720_split.json}
FFMPEG=${FFMPEG:-/gdata1/zhaojy/tools/ffmpeg/ffmpeg}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${TORCH_EXTENSIONS_DIR}" || true

cd "${REPO}"
