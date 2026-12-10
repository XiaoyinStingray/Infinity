#!/usr/bin/env python3
"""E2 eval: apply a trained suffix head to the E1 test dumps.

For every (clip, k_tx) in ``e1_arprofile`` it rebuilds the per-frame condition
stack from the dump, runs the head once (one step, fixed sigma), decodes through
the frozen VAE and reports LPIPS / DISTS / t-LPIPS next to:

```text
ar        the AR-only decode (no head)          -- A0
zero      no suffix information                 -- lower reference
ceiling   full GT code-sum                      -- faithful upper bound
head*     one row per --arms entry; the weights are the same, only the
          conditioning changes at inference (blind zeroes it)
```

An ``oracle`` arm replaces the head output with the GT code-sum (diagnostic) to
prove the decode path is not the bottleneck.

    python tools/diff_e2_eval.py --head .../e2_train/r02_pmax/ckpt.pth \
        --e1 .../e1_arprofile/r02 --arms pmax,blind,entropy,random \
        --out .../e2_eval/r02_pmax.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)
DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"


def get_args(argv=None):
    p = argparse.ArgumentParser(description="E2 eval on the E1 dumps")
    p.add_argument("--head", required=True)
    p.add_argument("--e1", required=True)
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--arms", default="pmax,blind,entropy,random")
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="debug: only N runs")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    from wavear import tok_vae
    from wavear.data import decode_yuv_clip
    from wavear.diff.head import SuffixHead
    from wavear.diff.testset import list_clips
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.token import scale_schedule
    from wavear.tok_metrics import Dists, Perceptual, recon_metrics

    blob = torch.load(args.head, map_location="cpu", weights_only=False)
    cfg = blob.get("args", {})
    mode = cfg.get("mode", "residual")
    model = SuffixHead(width=int(cfg.get("width", 128)),
                       blocks=int(cfg.get("blocks", 6)),
                       use_ar=(mode == "residual")).cuda().eval()
    model.load_state_dict(blob["model"])

    register_169()
    ladder = scales_for("1M", H_DIV_W_169)
    K = len(ladder)
    from wavear.grid import Grid, Scale

    grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=17)
    sched = scale_schedule(grid)
    height, width = sched[-1][1] * 16, sched[-1][2] * 16

    vae, report = tok_vae.load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to("cuda").eval()
    perceptual = Perceptual(device="cuda")
    dists = Dists(device="cuda")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    runs = sorted(Path(args.e1).glob("*/*/k*/metrics.json"))
    if args.limit:
        runs = runs[: args.limit]
    rows = []
    for metrics_path in runs:
        run_dir = metrics_path.parent
        stored = json.loads(metrics_path.read_text())
        set_name, clip_name, k_tx = stored["set"], stored["clip"], int(stored["k_tx"])
        specs = [c for c in list_clips(args.test_root, set_name) if c.name == clip_name]
        if len(specs) != 1:
            raise SystemExit(f"cannot resolve {set_name}/{clip_name}")
        clip = specs[0]
        meta = json.loads((run_dir / "meta.json").read_text())
        frames = int(meta["frames"])

        raw = decode_yuv_clip(
            clip.path, frames,
            source_height=clip.source_height, source_width=clip.source_width,
            source_fps=clip.source_fps, fps=16, height=height, width=width,
        )
        gt = (raw.unsqueeze(0).float().to("cuda") / 127.5 - 1.0).permute(0, 2, 1, 3, 4).contiguous()

        dump = torch.load(run_dir / "cells.pt", map_location="cpu", weights_only=False)
        unc = torch.load(run_dir / "uncertainty.pt", map_location="cpu", weights_only=False)
        q_ar = {c: t.float().cuda() for c, t in dump["q"].items()}
        # GT suffix cells come from the E1 clip dump if present, else skip oracle
        gt_suffix = None
        gt_path = run_dir.parent / "codes_gt.pt"
        if gt_path.exists():
            gblob = torch.load(gt_path, map_location="cpu", weights_only=False)
            gt_suffix = {c: t.float().cuda() for c, t in gblob["q"].items()}

        with torch.no_grad():
            for arm in arms:
                latents = []
                for t in range(frames):
                    q0 = {(k, 0): q_ar[(k, t)] for k in range(K)}
                    c_tx = tok_vae.sum_codes([[q0[(k, 0)] for k in range(K)]], sched, k_tx=k_tx).squeeze(2)
                    c_ar = tok_vae.sum_codes([[q0[(k, 0)] for k in range(K)]], sched).squeeze(2)
                    base = c_ar if mode == "residual" else c_tx
                    if t == 0:
                        latents.append(base)
                        continue
                    cell = (K - 1, t)
                    u = unc.get(cell)
                    if u is None:
                        latents.append(base)
                        continue
                    pmax = u["p_argmax"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
                    margin = u["margin"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
                    if arm == "pmax":
                        conf = torch.cat([pmax, margin], dim=1)
                    elif arm == "entropy":
                        ent = u["entropy"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
                        conf = torch.cat([ent, margin], dim=1)
                    elif arm == "blind":
                        conf = torch.zeros(1, 2, *c_tx.shape[-2:], device="cuda")
                    elif arm == "random":
                        idx = torch.randperm(pmax.shape[-1] * pmax.shape[-2], device="cuda")
                        conf = torch.cat([pmax.reshape(1, 1, -1)[:, :, idx].reshape(pmax.shape),
                                          margin], dim=1)
                    elif arm == "oracle":
                        if gt_suffix is None:
                            continue
                        latents.append(None)  # filled below
                        break
                    else:
                        raise SystemExit(f"unknown arm {arm}")
                    sigma = torch.full((1,), args.sigma, device="cuda")
                    x_t = (1 - args.sigma) * base + args.sigma * torch.randn_like(base)
                    x0, gate = model(x_t, sigma, base, c_tx, conf, c_ar=c_ar)
                    latents.append(base + gate * (x0 - base))
                if arm == "oracle":
                    if gt_suffix is None:
                        continue
                    q_full = {c: gt_suffix[c] for c in gt_suffix}
                    latents = [tok_vae.sum_codes(
                        [[q_full[(k, t)] for k in range(K)]], sched).squeeze(2)
                        for t in range(frames)]
                # each latent is (1,32,h,w); stack along a new time axis
                lat = torch.stack(latents, dim=2)
                rec = tok_vae.decode(vae, lat, temporal=False)
                m = recon_metrics(gt, rec, perceptual=perceptual, dists=dists).as_dict()
                rows.append({"set": set_name, "clip": clip_name, "k_tx": k_tx,
                             "arm": arm, **m})
        print(f"[e2-eval] {set_name}/{clip_name[:20]} k{k_tx}: "
              + " ".join(f"{a}={[r['lpips'] for r in rows if r['clip'] == clip_name and r['k_tx'] == k_tx and r['arm'] == a][0]:.4f}"
                         for a in arms if any(r['clip'] == clip_name and r['k_tx'] == k_tx and r['arm'] == a for r in rows)),
              flush=True)

    summary = {}
    for k_tx in sorted({r["k_tx"] for r in rows}):
        for arm in arms:
            sub = [r for r in rows if r["k_tx"] == k_tx and r["arm"] == arm]
            if not sub:
                continue
            summary[f"k{k_tx}/{arm}"] = {
                "clips": len(sub),
                "lpips": sum(r["lpips"] for r in sub) / len(sub),
                "dists": sum(r["dists"] for r in sub) / len(sub) if sub[0]["dists"] is not None else None,
                "t_lpips": sum(r["t_lpips"] for r in sub) / len(sub) if sub[0]["t_lpips"] is not None else None,
            }
    payload = {"tag": "diagnostic", "head": args.head, "mode": mode,
               "sigma": args.sigma, "rows": rows, "summary": summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
