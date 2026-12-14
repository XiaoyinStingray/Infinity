#!/bin/bash
# r05 staging driver: train a segment, then run the pixel evaluation of its
# checkpoint, inside this allocation (no extra queue slot).
#
#   STAGE_LIST=50                bash r05_stages.sh   # trend check, 1 card
#   STAGE_LIST=250,500,1000 WARM=... bash r05_stages.sh   # the 4-card run
#
# Each stage is a fresh `wavear.train` process (`--resume` + `--start-step`), so a
# crash costs one stage, and the evaluation sits between stages where the card is
# already ours.
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"
EXP="${EXP:-/gdata1/zhaojy/exp/ProjectInfinity}"
BASE="${BASE:-$EXP/ar/v1_720p_r05}"
RUN="${RUN:-r01}"
STAGE_LIST="${STAGE_LIST:-50}"
START_STEP0="${START_STEP0:-0}"
WARM="${WARM_START:?WARM_START must be r03 ckpt250}"
KTX="${KTX:-8}"
VAL_CLIPS="${VAL_CLIPS:-0}"
mkdir -p "${BASE}/${RUN}"
cd "${REPO}" || exit 1

prev="${START_STEP0}"
resume=""
for seg in $(echo "${STAGE_LIST}" | tr ',' ' '); do
  echo "=== [r05] train -> ${seg} (start=${prev} resume=${resume:-none}) ==="; date
  STEPS="${seg}" START_STEP="${prev}" RESUME="${resume}" MILESTONES="${seg}" \
  WARM_START="${WARM}" \
    bash "${REPO}/wavear/pbs/run_r05.sh" 2>&1 | tail -30
  echo "[r05] segment ${seg} exit=${PIPESTATUS[0]}"; date

  echo "=== [r05] pixel eval ckpt${seg} (3 UVG clips x k${KTX} + ${VAL_CLIPS} val) ==="; date
  BASE_OUT="${BASE}" RUN_DIR="${BASE}/${RUN}" STEPS="${seg}" KTX="${KTX}" \
  VAL_CLIPS="${VAL_CLIPS}" EXTRA_ARGS="--residual-bits" REPO="${REPO}" \
    bash "${REPO}/wavear/pbs/r04_milestones.sh" 2>&1 | tail -25
  date

  prev="${seg}"
  resume="${BASE}/${RUN}/ckpt_step${seg}.pth"
done
echo "=== [r05] all stages done ==="; date
