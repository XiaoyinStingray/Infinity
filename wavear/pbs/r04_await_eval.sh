#!/bin/bash
# Hold the card and wait for the milestone, then evaluate.  Used to grab an A800
# slot while the checkpoint is still ~30 min away.
set -u
CK="${CKPT:-/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_r04/r01/ckpt_step250.pth}"
for i in $(seq 1 50); do
  [ -f "$CK" ] && { echo "[await] ckpt present: $CK ($(date))"; break; }
  sleep 60
done
[ -f "$CK" ] || { echo "[await] $CK never appeared"; exit 1; }
exec bash /ghome/zhaojy/tasks/Infinity-r04/wavear/pbs/eval_r04_gate.sh
