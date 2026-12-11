#!/bin/bash
# One-shot memory sweep: measure the real peak for a few (adapters, window)
# points, so the formal run is chosen from numbers instead of estimates.
#
# Every OOM so far landed within 200 MiB of the ceiling for 8, 16 and 32 adapters
# alike, so the dominant term is the window itself (8 frames x 32 checkpointed
# blocks), not the adapter parameters.  One step per config on ONE GPU.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
export REPO
export PYTHONPATH="${REPO}:$(ls -d /gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages 2>/dev/null | head -1):${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTHONPATH:+expandable_segments:True}"
OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/r03_mem_sweep}"
mkdir -p "${OUT}"
SUMMARY="${OUT}/summary.txt"
: > "${SUMMARY}"

run_one() {
  local adapt="$1" win="$2"
  local run="sweep_a${adapt}_w${win}"
  echo "=== adapters=${adapt} window=${win} ==="
  env NPROC=1 STEPS=1 WINDOW="${win}" ADAPTER_EVERY=1 ADAPTER_LAYERS="0-$((adapt - 1))" \
      CAMPAIGN=_debug RUN="${run}" VAL_CLIPS=0 VAL_EVERY=0 MAX_MINUTES=25 \
      bash "${REPO}/wavear/pbs/run_r03.sh" > "${OUT}/${run}.log" 2>&1
  if grep -q "OutOfMemory" "${OUT}/${run}.log"; then
    echo "${adapt} ${win} OOM" | tee -a "${SUMMARY}"
    return
  fi
  /opt/conda/bin/python - "${adapt}" "${win}" \
      "/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/${run}/metrics.jsonl" <<'PY' | tee -a "${SUMMARY}"
import json, os, sys
a, w, path = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
if not rows:
    print(f"{a} {w} no-metrics")
else:
    r = rows[-1]
    print(f"{a} {w} peak={r['gpu_peak_gib']:.1f}GiB step={r['step_time_s']:.0f}s")
PY
}

# strongest first; stop as soon as one fits so we do not burn the slot
run_one 16 8
run_one 16 6
run_one 12 8
run_one 8 8

echo "=== summary ==="; cat "${SUMMARY}"
