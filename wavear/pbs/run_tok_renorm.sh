#!/bin/bash
# Temporal-kernel DC renormalisation: Phase 0 (DC ratio) then an alpha sweep,
# each alpha gated (t1 / UVG static / val) against r07.  Zero training.
set -uo pipefail
source "$(dirname "$0")/tok_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

CKPT=${CKPT:-${EXP}/tokenizer/t3_v1/r07/ckpt_step20000.pth}
OUT=${OUT:-${EXP}/tokenizer/t3_renorm/r01}
ALPHAS=${ALPHAS:-0.5,1.0}
mkdir -p "${OUT}"

echo "=== [renorm] Phase 0: DC ratio per conv"
"${PY}" tools/tok_kernel_renorm.py --vae "${VAE}" --ckpt "${CKPT}" \
  --report-only --out-dir "${OUT}" || echo "[renorm] report FAILED"

echo "=== [renorm] emit alpha packages: ${ALPHAS}"
"${PY}" tools/tok_kernel_renorm.py --vae "${VAE}" --ckpt "${CKPT}" \
  --alphas "${ALPHAS}" --out-dir "${OUT}" || echo "[renorm] projection FAILED"

for a in $(echo "${ALPHAS}" | tr ',' ' '); do
  pkg="${OUT}/ckpt_renorm_a${a}.pth"
  [ -f "${pkg}" ] || { echo "[renorm] ${pkg} missing, skip"; continue; }
  echo "=== [renorm] gates for alpha=${a}"
  ( CKPT="${pkg}" OUT="${OUT}/gates_a${a}" COUNT="${COUNT:-8}" FRAMES="${FRAMES:-8}" \
    bash "$(dirname "$0")/run_tok_t35_gates.sh" ) || echo "[renorm] gates a=${a} FAILED"
done

echo "=== [renorm] summary"
"${PY}" - <<PY || true
import json, pathlib
out = pathlib.Path("${OUT}")
b = json.loads((out / "dc_before.json").read_text())
print("dc_before:", {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in b.items() if k != "rows"})
for a in "${ALPHAS}".split(","):
    g = out / f"gates_a{a}"
    if not (g / "static.json").exists():
        print(f"a={a}: no gates")
        continue
    s = json.loads((g / "static.json").read_text())["summary"]
    v = json.loads((g / "val.json").read_text())["summary"]
    t = json.loads((g / "t1.json").read_text())
    print(f"a={a}: static {s['to_frame0_mean']:.4f} (base {s['baseline_to_frame0_mean']:.4f})"
          f" | to_prev {s['to_prev_mean']:.4f} | copy_psnr {s['copy_psnr']:.2f}"
          f" | dLPIPS {v['dLPIPS']:+.5f} dt-LPIPS {v['dt-LPIPS']:+.5f} dPSNR {v['dPSNR']:+.3f}"
          f" | t1 {t['bit_identical']}")
PY
