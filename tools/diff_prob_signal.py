#!/usr/bin/env python3
"""G0: does the AR's own probability predict its errors?

The E1 dump (`exp/diffusion/e1_arprofile/r01`) has, per suffix cell/token, the
decoded `q`/`bits` and the AR confidence (`entropy`, `margin`, `p_argmax`).
It does **not** have the GT bits, so this tool recomputes only the GT side
(re-encode the same clip with the frozen VAE) — no 2B decode is repeated, so it
costs minutes, not an A800 slot.

What it measures (PLAN §5 E1 / §6 G0):

```text
bit_err   mean |decoded_bit - gt_bit| over the 32 channels of a token
code_err  ||q_ar - q_gt||            (per token, latent L2)
rel_err   code_err / ||q_gt||
perc_err  per scale: replace only that scale's suffix cells with the AR q,
          decode one frame, LPIPS vs GT          (diagnostic, one frame/clip)
```

Then the predictive power of the AR confidence:

* AUROC(entropy / margin / p_argmax -> token bit_err above the median)
* calibration: deciles of `p_argmax` -> mean bit_err, and ECE
* cell level: Spearman(mean entropy, mean rel_err)
* gain by uncertainty quartile (how much of the error sits in the top quartile)

    python tools/diff_prob_signal.py --root exp/diffusion/e1_arprofile/r01 \
        --out exp/diffusion/e2_probcond/r01/prob_signal.json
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
    p = argparse.ArgumentParser(description="G0 probability signal")
    p.add_argument("--root", required=True, help="e1_arprofile run dir")
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--perc-frame", type=int, default=-1,
                   help="frame index for the per-scale perceptual probe (-1 = middle)")
    p.add_argument("--skip-perceptual", action="store_true")
    return p.parse_args(argv)


# ----------------------------------------------------------------------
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


def median(values):
    v = sorted(values)
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2.0


def calibration(scores, errors, bins: int = 10):
    """Deciles of ``scores`` -> (mean score, mean error, count); plus ECE."""
    pairs = sorted(zip(scores, errors), key=lambda p: p[0])
    n = len(pairs)
    out, ece = [], 0.0
    for b in range(bins):
        lo, hi = b * n // bins, (b + 1) * n // bins
        chunk = pairs[lo:hi]
        if not chunk:
            continue
        mean_s = sum(s for s, _ in chunk) / len(chunk)
        mean_e = sum(e for _, e in chunk) / len(chunk)
        out.append({"bin": b, "n": len(chunk), "mean_p": mean_s,
                    "mean_bit_err": mean_e})
        ece += abs(mean_s - (1.0 - mean_e)) * len(chunk) / n
    return out, ece


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    args = get_args(argv)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from wavear import tok_vae
    from wavear.data import decode_yuv_clip
    from wavear.diff.testset import list_clips
    from wavear.token import ClipCodes, scale_schedule
    from wavear.tok_metrics import Perceptual
    from wavear.grid import Grid, Scale
    from wavear.resolution import H_DIV_W_169, register_169, scales_for

    root = Path(args.root)
    runs = sorted(root.glob("*/*/k*/metrics.json"))
    if not runs:
        raise SystemExit(f"no runs under {root}")
    # schedule/meta come from the run's meta.json
    meta0 = json.loads((runs[0].parent / "meta.json").read_text())
    num_scales = int(meta0["num_scales"])
    height, width = int(meta0["height"]), int(meta0["width"])

    register_169()
    ladder = scales_for("1M", H_DIV_W_169)
    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
        frames=args.frames,
    )
    sched = scale_schedule(grid)
    if len(sched) != num_scales:
        raise SystemExit(f"schedule {len(sched)} scales != meta {num_scales}")

    vae, report = tok_vae.load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device)

    rows = []
    token_stats = {"entropy": [], "margin": [], "p_argmax": [], "bit_err": [],
                   "rel_err": [], "code_err": []}
    cell_stats = {"entropy": [], "rel_err": []}
    perc_rows = []

    clip_cache = {}
    for metrics_path in runs:
        run_dir = metrics_path.parent
        clip_dir = run_dir.parent
        metrics = json.loads(metrics_path.read_text())
        set_name, clip_name, k_tx = metrics["set"], metrics["clip"], int(metrics["k_tx"])
        if (set_name, clip_name) not in clip_cache:
            specs = [c for c in list_clips(args.test_root, set_name) if c.name == clip_name]
            if len(specs) != 1:
                raise SystemExit(f"cannot resolve {set_name}/{clip_name}")
            clip_cache[(set_name, clip_name)] = specs[0]
        clip = clip_cache[(set_name, clip_name)]

        # GT side: frames -> VAE -> codes (bits are what the dump lacks)
        raw = decode_yuv_clip(
            clip.path, args.frames,
            source_height=clip.source_height, source_width=clip.source_width,
            source_fps=clip.source_fps, fps=args.fps, height=height, width=width,
        )
        gt_frames = (raw.unsqueeze(0).float().to(args.device) / 127.5 - 1.0)
        gt_frames = gt_frames.permute(0, 2, 1, 3, 4).contiguous()  # (B,3,T,H,W)
        with torch.no_grad():
            gt_codes, _ = tok_vae.encode_clip(vae, gt_frames, sched, temporal=False)

        cells = torch.load(run_dir / "cells.pt", map_location="cpu", weights_only=False)
        unc = torch.load(run_dir / "uncertainty.pt", map_location="cpu", weights_only=False)
        ar_bits = cells["bits"]
        ar_q = cells["q"]

        run_tokens = {"entropy": [], "margin": [], "p_argmax": [], "bit_err": [],
                      "rel_err": [], "code_err": []}
        for cell, u in unc.items():
            if cell not in ar_bits:
                continue
            gt_b = gt_codes.bits_by_cell[cell].reshape(-1).float().cpu()
            ar_b = ar_bits[cell].reshape(-1).float()
            n = min(gt_b.numel(), ar_b.numel())
            gt_b, ar_b = gt_b[:n], ar_b[:n]
            # per-token: 32 channels -> mean absolute error
            bit_err = (ar_b.view(-1, 32) - gt_b.view(-1, 32)).abs().mean(-1)
            gt_q = gt_codes.q_by_cell[cell].reshape(
                gt_codes.q_by_cell[cell].shape[0], 32, -1).float().cpu()
            ar_qt = ar_q[cell].reshape(ar_q[cell].shape[0], 32, -1).float().cpu()
            m = min(gt_q.shape[-1], ar_qt.shape[-1])
            diff = (ar_qt[..., :m] - gt_q[..., :m]).pow(2).sum(1).sqrt().reshape(-1)
            norm = gt_q[..., :m].pow(2).sum(1).sqrt().reshape(-1).clamp_min(1e-8)
            cnt = min(bit_err.numel(), diff.numel())
            ent = u["entropy"].reshape(-1)[:cnt]
            mar = u["margin"].reshape(-1)[:cnt]
            par = u["p_argmax"].reshape(-1)[:cnt]
            for key, val in (("entropy", ent), ("margin", mar), ("p_argmax", par),
                             ("bit_err", bit_err[:cnt]), ("rel_err", diff[:cnt] / norm[:cnt]),
                             ("code_err", diff[:cnt])):
                token_stats[key].extend(val.tolist())
                run_tokens[key].extend(val.tolist())
            cell_stats["entropy"].append(float(ent.mean()))
            cell_stats["rel_err"].append(float((diff[:cnt] / norm[:cnt]).mean()))

        med_bit = median(run_tokens["bit_err"])
        med_rel = median(run_tokens["rel_err"])
        rows.append({
            "set": set_name, "clip": clip_name, "k_tx": k_tx,
            "tokens": len(run_tokens["bit_err"]),
            "bit_err_mean": sum(run_tokens["bit_err"]) / len(run_tokens["bit_err"]),
            "rel_err_mean": sum(run_tokens["rel_err"]) / len(run_tokens["rel_err"]),
            "auroc_entropy_bit": auroc(run_tokens["entropy"],
                                       [1 if v > med_bit else 0 for v in run_tokens["bit_err"]]),
            "auroc_margin_bit": auroc(run_tokens["margin"],
                                      [1 if v > med_bit else 0 for v in run_tokens["bit_err"]]),
            "auroc_p_argmax_bit": auroc(run_tokens["p_argmax"],
                                        [1 if v > med_bit else 0 for v in run_tokens["bit_err"]]),
            "auroc_entropy_rel": auroc(run_tokens["entropy"],
                                       [1 if v > med_rel else 0 for v in run_tokens["rel_err"]]),
            "spearman_entropy_bit": spearman(run_tokens["entropy"], run_tokens["bit_err"]),
        })
        print(f"[g0] {set_name}/{clip_name} k{k_tx}: bit_err {rows[-1]['bit_err_mean']:.4f} "
              f"rel_err {rows[-1]['rel_err_mean']:.3f} "
              f"AUC(ent->bit) {rows[-1]['auroc_entropy_bit']} "
              f"AUC(pmax->bit) {rows[-1]['auroc_p_argmax_bit']}", flush=True)

        # per-scale perceptual probe on one frame
        if not args.skip_perceptual:
            t = args.perc_frame if args.perc_frame >= 0 else args.frames // 2
            gt_t = gt_frames[:, :, t:t + 1]
            for k in range(k_tx, num_scales):
                # only scale k differs; every other cell stays GT
                q_mix = dict(gt_codes.q_by_cell)
                if (k, t) in ar_q:
                    q_mix[(k, t)] = ar_q[(k, t)].to(gt_frames.device)
                codes_mix = ClipCodes(q_by_cell=q_mix, bits_by_cell={},
                                      scale_schedule=sched)
                summed = tok_vae.sum_codes_from_cells(codes_mix, frames=(t,))
                with torch.no_grad():
                    rec = tok_vae.decode(vae, summed, temporal=False)
                    lp = float(perceptual(gt_t, rec))
                perc_rows.append({"set": set_name, "clip": clip_name, "k_tx": k_tx,
                                  "scale": k, "lpips": lp})
            print(f"[g0]   per-scale probe on frame {t}: "
                  f"{[round(r['lpips'], 4) for r in perc_rows if r['clip'] == clip_name and r['k_tx'] == k_tx]}",
                  flush=True)

    cal, ece = calibration(token_stats["p_argmax"], token_stats["bit_err"])
    med_bit = median(token_stats["bit_err"])
    med_rel = median(token_stats["rel_err"])
    quart = sorted(token_stats["entropy"])
    q75 = quart[int(0.75 * (len(quart) - 1))]
    top = [e for s, e in zip(token_stats["entropy"], token_stats["bit_err"]) if s >= q75]
    payload = {
        "tag": "diagnostic",
        "root": str(root),
        "tokens": len(token_stats["bit_err"]),
        "runs": rows,
        "overall": {
            "bit_err_mean": sum(token_stats["bit_err"]) / len(token_stats["bit_err"]),
            "rel_err_mean": sum(token_stats["rel_err"]) / len(token_stats["rel_err"]),
            "auroc_entropy_bit": auroc(token_stats["entropy"],
                                       [1 if v > med_bit else 0 for v in token_stats["bit_err"]]),
            "auroc_margin_bit": auroc(token_stats["margin"],
                                      [1 if v > med_bit else 0 for v in token_stats["bit_err"]]),
            "auroc_p_argmax_bit": auroc(token_stats["p_argmax"],
                                        [1 if v > med_bit else 0 for v in token_stats["bit_err"]]),
            "auroc_entropy_rel": auroc(token_stats["entropy"],
                                       [1 if v > med_rel else 0 for v in token_stats["rel_err"]]),
            "spearman_entropy_bit": spearman(token_stats["entropy"], token_stats["bit_err"]),
            "cell_spearman_entropy_rel": spearman(cell_stats["entropy"], cell_stats["rel_err"]),
            "top_entropy_quartile_bit_err": sum(top) / max(len(top), 1),
            "all_bit_err": sum(token_stats["bit_err"]) / len(token_stats["bit_err"]),
            "ece_p_argmax": ece,
        },
        "calibration": cal,
        "per_scale_perceptual": perc_rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["overall"], indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
