#!/usr/bin/env python3
"""Temporal-kernel DC renormalisation (zero-training T3.5 candidate, H2).

A causal 3D conv reproduces the 2D kernel's response to a **static** input only
if its temporal taps sum to the current-frame tap:

    W_cur + Σ_past W_past = W_cur   <=>   Σ_past W_past = 0

So the only non-degenerate "renormalisation" is to project the past taps onto
the sum-zero subspace (per output channel):

    W_past <- W_past - mean_t(W_past)          (alpha = 1)
    W_past <- (1 - alpha) W_past + alpha (W_past - mean_t(W_past))

Properties: the current-frame slice is untouched (T=1 stays bit-identical), no
encoder/quantiser change (q/bits/bpp unchanged), no training.

Phase 0 (`--report-only`) prints the DC ratio

    rho = ||W_cur + Σ_past W_past|| / ||W_cur||

per conv; rho ~= 1 means the past taps are already zero-sum and the projection
would be a no-op.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser(description="temporal kernel DC renormalisation")
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True, help="T3-20k package (r07)")
    p.add_argument("--alphas", default="0.5,1.0",
                   help="comma list of alpha values to emit (empty = report only)")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def _convs(module):
    return [(name, m) for name, m in module.named_modules() if isinstance(m, nn.Conv3d)]


def dc_report(decoder) -> dict:
    rows = []
    for name, conv in _convs(decoder):
        w = conv.weight.detach().float()
        if w.shape[2] < 2:
            continue
        cur = w[..., -1, :, :]
        past = w[..., :-1, :, :].sum(dim=2)
        num = (cur + past).norm().item()
        den = cur.norm().item()
        rows.append(
            {
                "conv": name,
                "k_t": int(w.shape[2]),
                "rho": num / max(den, 1e-12),
                "past_dc_rel": past.norm().item() / max(den, 1e-12),
            }
        )
    rhos = torch.tensor([r["rho"] for r in rows])
    return {
        "convs": len(rows),
        "rho_mean": float(rhos.mean()),
        "rho_median": float(rhos.median()),
        "rho_min": float(rhos.min()),
        "rho_max": float(rhos.max()),
        "convs_rho_lt_095": int((rhos < 0.95).sum()),
        "convs_rho_lt_099": int((rhos < 0.99).sum()),
        "rows": sorted(rows, key=lambda r: r["rho"]),
    }


def project(decoder, alpha: float) -> int:
    """Zero-sum the past taps with strength ``alpha``; returns convs touched."""
    touched = 0
    for _, conv in _convs(decoder):
        w = conv.weight.data
        if w.shape[2] < 2:
            continue
        past = w[..., :-1, :, :]
        mean = past.mean(dim=2, keepdim=True)
        past.sub_(alpha * mean)  # alpha=1 -> sum over taps is exactly 0
        touched += 1
    return touched


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.tok_vae import load_vae_2d
    from wavear.tok_inflate import build_vae_3d, inflate_args, load_inflated

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    vae2d, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=False)
    load_inflated(vae2d, vae3d)
    vae3d.load_state_dict(state, strict=True)
    vae3d.eval()

    before = dc_report(vae3d.decoder)
    (out / "dc_before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in before.items() if k != "rows"}, indent=2))
    if before["convs_rho_lt_099"] == 0:
        print("[renorm] H2 not supported: every conv already has rho >= 0.99")

    if args.report_only or not args.alphas.strip():
        return 0

    # work on a CPU copy of the state so each alpha starts from r07
    for alpha in [float(a) for a in args.alphas.split(",") if a.strip()]:
        dec = vae3d.decoder
        dec.load_state_dict(
            {k.replace("decoder.", "", 1): v for k, v in state.items() if k.startswith("decoder.")},
            strict=True,
        )
        touched = project(dec, alpha)
        after = dc_report(dec)
        new_state = dict(state)
        for key, value in dec.state_dict().items():
            new_state[f"decoder.{key}"] = value
        payload = dict(blob) if isinstance(blob, dict) else {"model": new_state}
        payload["model"] = new_state
        payload["extra"] = {
            **(payload.get("extra") or {}),
            "renorm_alpha": alpha,
            "renorm_convs": touched,
            "renorm_rho_mean_after": after["rho_mean"],
        }
        path = out / f"ckpt_renorm_a{alpha:g}.pth"
        torch.save(payload, path)
        (out / f"dc_after_a{alpha:g}.json").write_text(
            json.dumps({k: v for k, v in after.items() if k != "rows"}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[renorm] alpha={alpha}: touched={touched} "
            f"rho_mean {before['rho_mean']:.4f} -> {after['rho_mean']:.4f} -> {path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
