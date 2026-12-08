#!/bin/bash
# D2 pre-flight: the extractor on the real 2B at 720p, 1 clip x 1 k_tx x T=5.
# 720p *inference* fits in 24G (proved by the re-decode runs), so this can run
# on G121 before the A800 job starts.  6-8 min.
#   ssh G121 bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/on_g121_ar.sh \
#       bash /ghome/zhaojy/tasks/Infinity-diff/wavear/pbs/run_diff_e1_preflight.sh
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../.." && pwd)}
EXP=${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}
OUT=${OUT:-${EXP}/diffusion/_debug/e1_preflight/r01}
PY=${PY:-/gdata1/zhaojy/envs/infinity/venv/bin/python}
CKPT=${CKPT:-${EXP}/ar/v1_720p_probe/r01/ckpt_step250.pth}

export HOME=${HOME:-/gdata1/zhaojy}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}
mkdir -p "${OUT}" || true
cd "${REPO}" || exit 2

echo "[preflight] repo=${REPO} out=${OUT} ckpt=${CKPT} $(date -u +%FT%TZ)"
"${PY}" tools/diff_ar_extract.py \
  --model-args "${REPO}/wavear/pbs/model_args_2b.json" \
  --ckpt "${CKPT}" \
  --pn 1M \
  --frames 5 --i-period 33 --k-tx 4 \
  --clips "uvg:Beauty" \
  --out "${OUT}" 2>&1 | tee "${OUT}/run.log" | tail -25
echo "[preflight] extract exit=${PIPESTATUS[0]}"

"${PY}" tools/diff_ar_analysis.py --root "${OUT}" --out "${OUT}/analysis.json" 2>&1 | tail -15
echo "[preflight] analysis exit=$? $(date -u +%FT%TZ)"
cat "${OUT}/uvg/Beauty_1920x1080_120fps_420_8bit_YUV/k4/metrics.json" 2>/dev/null | head -40
