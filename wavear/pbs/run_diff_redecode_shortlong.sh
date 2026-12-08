#!/bin/bash
# Second re-decode pass: isolate the *short/long* fix from the state-prefix fix.
#   OLD_RECON = r01/new_recon.pt  (state fixed, short/long still missing)
#   OUT       = r02               (state + short/long, i.e. the training model)
# Run: ssh G121 bash .../on_g121_ar.sh bash .../run_diff_redecode_shortlong.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=${OUT:-/gdata1/zhaojy/exp/ProjectInfinity/diffusion/_debug/state_bug_delta/r02}
export OLD_RECON=${OLD_RECON:-/gdata1/zhaojy/exp/ProjectInfinity/diffusion/_debug/state_bug_delta/r01/new_recon.pt}
exec bash "${HERE}/run_diff_redecode.sh"
