#!/bin/bash
# 2-clip smoke of the E2 cache path on G121 (r01 ckpt: r02 is not ready yet).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export SHARDS=1
export OUT=${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/diffusion/_debug/e2_cache_smoke}
export CKPT=${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe/r01/ckpt_step1000.pth}
export CLIPS=${CLIPS:-2}
export K_TX=${K_TX:-8}
export FRAMES=${FRAMES:-17}
exec bash "${HERE}/run_diff_e2_cache.sh"
