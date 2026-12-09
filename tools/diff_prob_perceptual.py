#!/usr/bin/env python3
"""G0 (corrected label): does AR confidence predict *perceptual* damage?

Infinity's AR is a **generative** prior: it is trained to produce a plausible
sample, not to reproduce the source codes.  So bit error / latent error are the
wrong target for G0 (review 2026-12-09): a 46% bit error just means it sampled
another plausible answer.

The right question is whether the AR's confidence localises **perceptual**
damage.  For one cell at a time we put the AR's q back into an otherwise-GT
code-sum, decode that frame and measure the LPIPS increase over the all-GT
decode:

```text
damage(k, t) = LPIPS(gt_t, decode(mix with cell (k,t) = AR)) - LPIPS(gt_t, decode(all GT))
```

Then, per run, we split the cells at their median damage (content-controlled)
and ask whether `entropy` / `margin` / `p_argmax` separate the worse half.

    python tools/diff_prob_perceptual.py --root exp/diffusion/e1_arprofile/r01 \
        --out exp/diffusion/e2_probcond/r02/perceptual.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)
DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"


def get_args(argv=None):
    p = argparse.ArgumentParser(description="G0 perceptual-damage signal")
    p.add_argument("--root", required=True)
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--probe-frames", default="4,12",
                   help="frame indices used for the per-cell probe")
    return p.parse_args(argv)


def _rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = _rankdata(x), _rankdata(y)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if dx == 0 or dy == 0 else num / (dx * dy)


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    pos = sum(1 for _, l in pairs if l)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        rank_sum += avg * sum(1 for k in range(i, j + 1) if pairs[k][1])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def median(v):
    s = sorted(v)
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


def main(argv=None) -> int:
    args = get_args(argv)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from wavear import tok_vae
    from wavear.data import decode_yuv_clip
    from wavear.diff.testset import list_clips
    from wavear.grid import Grid, Scale
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.token import ClipCodes, scale_schedule
    from wavear.tok_metrics import Perceptual

    probe_frames = [int(x) for x in args.probe_frames.split(",") if x.strip()]
    root = Path(args.root)
    runs = sorted(root.glob("*/*/k*/metrics.json"))
    if not runs:
        raise SystemExit(f"no runs under {root}")
    meta0 = json.loads((runs[0].parent / "meta.json").read_text())
    num_scales = int(meta0["num_scales"])
    height, width = int(meta0["height"]), int(meta0["width"])

    register_169()
    ladder = scales_for("1M", H_DIV_W_169)
    grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=args.frames)
    sched = scale_schedule(grid)

    vae, report = tok_vae.load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device)

    cells = []
    clip_cache = {}
    for metrics_path in runs:
        run_dir = metrics_path.parent
        metrics = json.loads(metrics_path.read_text())
        set_name, clip_name, k_tx = metrics["set"], metrics["clip"], int(metrics["k_tx"])
        if (set_name, clip_name) not in clip_cache:
            specs = [c for c in list_clips(args.test_root, set_name) if c.name == clip_name]
            if len(specs) != 1:
                raise SystemExit(f"cannot resolve {set_name}/{clip_name}")
            clip_cache[(set_name, clip_name)] = specs[0]
        clip = clip_cache[(set_name, clip_name)]

        raw = decode_yuv_clip(
            clip.path, args.frames,
            source_height=clip.source_height, source_width=clip.source_width,
            source_fps=clip.source_fps, fps=args.fps, height=height, width=width,
        )
        gt = (raw.unsqueeze(0).float().to(args.device) / 127.5 - 1.0).permute(0, 2, 1, 3, 4).contiguous()
        with torch.no_grad():
            gt_codes, _ = tok_vae.encode_clip(vae, gt, sched, temporal=False)

        dump = torch.load(run_dir / "cells.pt", map_location="cpu", weights_only=False)
        unc = torch.load(run_dir / "uncertainty.pt", map_location="cpu", weights_only=False)
        ar_q = dump["q"]

        run_rows = []
        for t in probe_frames:
            if t >= args.frames:
                continue
            gt_t = gt[:, :, t:t + 1]
            base_codes = ClipCodes(q_by_cell=dict(gt_codes.q_by_cell), bits_by_cell={},
                                   scale_schedule=sched)
            with torch.no_grad():
                base = tok_vae.decode(
                    vae, tok_vae.sum_codes_from_cells(base_codes, frames=(t,)), temporal=False
                )
                base_lp = float(perceptual(gt_t, base))
            for k in range(k_tx, num_scales):
                cell = (k, t)
                if cell not in ar_q:
                    continue
                q_mix = dict(gt_codes.q_by_cell)
                q_mix[cell] = ar_q[cell].to(gt.device)
                codes_mix = ClipCodes(q_by_cell=q_mix, bits_by_cell={}, scale_schedule=sched)
                with torch.no_grad():
                    rec = tok_vae.decode(
                        vae, tok_vae.sum_codes_from_cells(codes_mix, frames=(t,)),
                        temporal=False,
                    )
                    lp = float(perceptual(gt_t, rec))
                u = unc.get(cell)
                if u is None:
                    continue
                gt_q = gt_codes.q_by_cell[cell].float().cpu()
                ar_qt = ar_q[cell].float().cpu()
                m = min(gt_q.shape[-1], ar_qt.shape[-1])
                rel = ((ar_qt[..., :m] - gt_q[..., :m]).pow(2).sum(1).sqrt()
                       / gt_q[..., :m].pow(2).sum(1).sqrt().clamp_min(1e-8)).mean().item()
                run_rows.append({
                    "set": set_name, "clip": clip_name, "k_tx": k_tx, "k": k,
                    "frame": t, "damage": lp - base_lp, "lpips": lp,
                    "baseline_lpips": base_lp,
                    "entropy": float(u["entropy"].mean()),
                    "margin": float(u["margin"].mean()),
                    "p_argmax": float(u["p_argmax"].mean()),
                    "rel_err": rel,
                })
        # content-controlled label: above this run's median damage
        med = median([r["damage"] for r in run_rows])
        for r in run_rows:
            r["high_damage"] = int(r["damage"] > med)
        cells.extend(run_rows)
        print(f"[g0p] {set_name}/{clip_name} k{k_tx}: cells {len(run_rows)} "
              f"damage {min(r['damage'] for r in run_rows):.4f}..{max(r['damage'] for r in run_rows):.4f}",
              flush=True)

    labels = [r["high_damage"] for r in cells]
    payload = {
        "tag": "diagnostic",
        "root": str(root),
        "cells": len(cells),
        "auroc_entropy": auroc([r["entropy"] for r in cells], labels),
        "auroc_margin": auroc([r["margin"] for r in cells], labels),
        "auroc_p_argmax": auroc([r["p_argmax"] for r in cells], labels),
        "auroc_rel_err": auroc([r["rel_err"] for r in cells], labels),
        "spearman_entropy": spearman([r["entropy"] for r in cells],
                                     [r["damage"] for r in cells]),
        "spearman_rel_err": spearman([r["rel_err"] for r in cells],
                                     [r["damage"] for r in cells]),
        "damage_median": median([r["damage"] for r in cells]),
        "damage_max": max(r["damage"] for r in cells),
        "rows": cells,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
