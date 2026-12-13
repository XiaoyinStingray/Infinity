#!/bin/bash
# Per-milestone R-D on the three UVG clips, **per clip** and per k_tx.
#
# Why a script and not "let the training loop do it": eval needs the tokenizer
# decode (a separate, memory-hungry phase) and the training job must not pay it
# every 250 steps.  So: after a milestone lands, run this.
#
#   env STEPS="250 500" bash r04_milestones.sh          # both milestones
#   env STEPS=250 KTX="8 10" CLIPS="HoneyBee Beauty Bosphorus" ...
#
# Selection discipline (AGENTS 7.5 B): the *delivered* checkpoint is chosen on
# **val**; UVG is reported for every milestone as a curve and must not be used to
# pick the milestone (or it stops being a test set).  The plan's "take the best
# gate milestone" therefore has to be read as "the best *val* milestone, with the
# UVG curve reported alongside".
set -u
set -o pipefail
BASE_OUT="${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04}"
CAMPAIGN_DIR="${CAMPAIGN_DIR:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04}"
RUN_DIR="${RUN_DIR:-${CAMPAIGN_DIR}/r01}"
STEPS="${STEPS:-250 500}"
KTX="${KTX:-8 10}"
CLIPS="${CLIPS:-HoneyBee Beauty Bosphorus}"
PY="${PY:-/opt/conda/bin/python}"
REPO="${REPO:-/ghome/zhaojy/tasks/Infinity}"

for step in ${STEPS}; do
  ckpt="${RUN_DIR}/ckpt_step${step}.pth"
  if [ ! -f "${ckpt}" ]; then
    echo "[milestones] ${ckpt} missing -- skipped"
    continue
  fi
  echo "=== milestone ${step} (${ckpt}) ==="
  CKPT="${ckpt}" TAG="ckpt${step}" CLIPS="${CLIPS}" KTX="${KTX}" \
  OUT="${BASE_OUT}/eval_ckpt${step}" FRAMES="${FRAMES:-17}" \
    bash "${REPO}/wavear/pbs/eval_r04_gate.sh" 2>&1 | tail -12
  EXTRA_ARGS="" \
  "${PY}" -u -m wavear.eval_metrics --root "${BASE_OUT}/eval_ckpt${step}" 2>&1 | tail -6
done

echo
echo "================ per-clip table (UVG, T=${FRAMES:-17}) ================"
"${PY}" - <<PY
import json, os
base = "${BASE_OUT}"
steps = "${STEPS}".split()
clips = "${CLIPS}".split()
ks = [int(x) for x in "${KTX}".split()]
print(f"{'clip':10s} {'k':>2s} " + " ".join(f"{'ckpt'+s:>22s}" for s in steps))
for clip in clips:
    for k in ks:
        cells = []
        for s in steps:
            d = os.path.join(base, f"eval_ckpt{s}", f"{clip}_k{k}")
            m, e = os.path.join(d, "meta.json"), os.path.join(d, "metrics_eval.json")
            if not (os.path.exists(m) and os.path.exists(e)):
                cells.append(f"{'—':>22s}")
                continue
            M, S = json.load(open(m)), json.load(open(e))
            cells.append(
                f"{S.get('lpips', float('nan')):.4f}/{M.get('rate_bpp_ideal', float('nan')):.4f}"
                .rjust(22)
            )
        print(f"{clip:10s} {k:2d} " + " ".join(cells))
print()
print("cell = LPIPS / rate_bpp_ideal.  Per clip on purpose: a 3-clip mean hides HoneyBee.")
PY
