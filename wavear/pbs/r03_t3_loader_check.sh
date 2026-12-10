#!/bin/bash
# T3 loader self-check, WITHOUT the T3 package (it is not released yet).
#
# The real package is "2D VAE -> inflate -> load the fine-tuned state", so we can
# exercise the whole path with a state dict we build ourselves: inflate the stock
# 2D VAE, save it in the package format ({"model": state}), then load it through
# wavear.tokenizer.load_tokenizer exactly like the AR will.
#
# What this proves: load_tokenizer's t3 branch (strict load, sha256 pin, temporal
# flag), and that tokenizer.encode/decode run with temporal=True and produce
# finite pixels.  What it does NOT prove: the quality of the real T3 (that needs
# the 20k ckpt + the T=1 drift / zero-shot I-frame diagnostics).
#
#   ssh G121 env CUDA_VISIBLE_DEVICES=0 bash <clone>/wavear/pbs/on_g121_ar.sh \
#       bash <clone>/wavear/pbs/r03_t3_loader_check.sh
set -u
set -o pipefail
REPO="${REPO:-/ghome/zhaojy/tasks/InfinityR03}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
cd "${REPO}" || exit 1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/gdata1/zhaojy/.cache/torch_extensions}"
export HF_HOME="${HF_HOME:-/gdata1/zhaojy/.cache/hf}"

/opt/conda/bin/python - <<'PY'
import json
import os
import torch

from wavear.tok_inflate import build_vae_3d, inflate_args, load_inflated
from wavear.tokenizer import load_tokenizer, sha256_file
from wavear.tok_vae import load_vae_2d

VAE = "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
TMP = "/gdata1/zhaojy/exp/ProjectInfinity/ar/_debug/r03_fake_t3.pth"

print("[check] building the inflated 3D VAE from the stock 2D one")
vae2d, report = load_vae_2d(VAE, test_mode=True)
assert report.ok, report.as_dict()
args3d = inflate_args(vae2d.args, use_checkpoint=True)
vae3d = build_vae_3d(args3d, trainable=False)
inflate = load_inflated(vae2d, vae3d)
print("[check] inflate:", json.dumps(inflate.as_dict()))
torch.save({"model": vae3d.state_dict(), "step": 0}, TMP)
print("[check] fake package:", TMP, "sha:", sha256_file(TMP)[:16])
del vae3d
torch.cuda.empty_cache()

print("[check] load_tokenizer(t3)")
tok = load_tokenizer(VAE, vae_type=32, ckpt=TMP, chunk=2, device="cuda",
                     require_sha256=sha256_file(TMP))
print("[check] describe:", json.dumps(tok.describe(), sort_keys=True))
assert tok.temporal and tok.kind == "t3"

frames = 4
pixels = (torch.rand(1, frames, 3, 720, 1280, device="cuda") * 2 - 1)
schedule = tuple((1, h, w) for h, w in [
    (1, 1), (2, 2), (3, 3), (4, 7), (6, 11), (8, 14), (12, 21),
    (16, 28), (20, 36), (24, 43), (32, 57), (40, 71), (45, 80),
])
with torch.no_grad():
    codes = tok.encode(pixels, schedule)
    print("[check] codes:", codes.describe())
    q_list = [[codes.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(frames)]
    from wavear.tok_vae import sum_codes
    summed = sum_codes(q_list, schedule)
    recon = tok.decode(summed)
print("[check] recon:", tuple(recon.shape), "finite:", bool(torch.isfinite(recon).all()),
      "range:", float(recon.min()), float(recon.max()))
assert recon.shape == (1, 3, frames, 720, 1280)
assert torch.isfinite(recon).all()
os.remove(TMP)
print("[check] OK (t3 loader + temporal encode/decode); fake package removed")
PY
