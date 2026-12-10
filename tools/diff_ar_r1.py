#!/usr/bin/env python3
"""R1: how many bpp is the AR's generated suffix actually worth?

The first pass compared AR points (6 clips, T=17) against D0's truncation ladder
(11 clips, T=33) -- different protocols.  This tool recomputes the truncation
ladder on **exactly the E1 clips at T=17**, so both curves share the clip set,
the decode, the metrics and the frame count.  Then, per clip:

```text
ar@k_tx        (bpp_ar, LPIPS_ar)
trunc@same bpp LPIPS of the pure truncation ladder interpolated at bpp_ar
delta          LPIPS_trunc - LPIPS_ar          (>0: the AR's suffix earns its bits)
```

A negative delta means "at the same rate, transmitting more scales wins" -- a
rate-allocation statement, not a diffusion one.  It is a **fidelity** metric
(LPIPS-to-GT), where a generative prior is structurally penalised; say so
whenever the number is quoted.

    python tools/diff_ar_r1.py --e1 exp/diffusion/e1_arprofile/r01 \
        --out exp/diffusion/e1_arprofile/r1/r01/r1.json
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
    p = argparse.ArgumentParser(description="R1 matched-bpp truncation on the E1 clips")
    p.add_argument("--e1", required=True, help="e1_arprofile run dir")
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--k-tx", default="4,6,8")
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    return p.parse_args(argv)


def interp_lpips(ladder: dict[int, dict], bpp: float) -> float | None:
    """LPIPS of the truncation ladder at an arbitrary bpp (monotone, linear)."""
    pts = sorted((row["bpp"], row["lpips"]) for row in ladder.values())
    if not pts:
        return None
    if bpp <= pts[0][0]:
        return pts[0][1]
    if bpp >= pts[-1][0]:
        return pts[-1][1]
    for (b0, l0), (b1, l1) in zip(pts, pts[1:]):
        if b0 <= bpp <= b1:
            w = 0.0 if b1 == b0 else (bpp - b0) / (b1 - b0)
            return l0 + w * (l1 - l0)
    return None


def main(argv=None) -> int:
    args = get_args(argv)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from wavear.data import decode_yuv_clip
    from wavear.diff.testset import list_clips
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.tok_ladder import ladder_for_clip
    from wavear.tok_metrics import Dists, Perceptual
    from wavear.tok_vae import load_vae_2d, schedule_169, to_bcthw
    from wavear.grid import Grid, Scale
    from wavear.token import scale_schedule

    k_txs = [int(x) for x in args.k_tx.split(",") if x.strip()]
    e1_root = Path(args.e1)
    runs = sorted(e1_root.glob("*/*/k*/metrics.json"))
    if not runs:
        raise SystemExit(f"no E1 runs under {e1_root}")

    register_169()
    ladder = scales_for("1M", H_DIV_W_169)
    grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=args.frames)
    sched = scale_schedule(grid)
    height, width = sched[-1][1] * 16, sched[-1][2] * 16

    vae, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device)
    dists = Dists(device=args.device)

    # group the E1 runs by clip
    by_clip: dict[tuple[str, str], dict[int, dict]] = {}
    for path in runs:
        meta = json.loads(path.read_text())
        key = (meta["set"], meta["clip"])
        by_clip.setdefault(key, {})[int(meta["k_tx"])] = meta

    rows = []
    for (set_name, clip_name), ar_by_k in sorted(by_clip.items()):
        specs = [c for c in list_clips(args.test_root, set_name) if c.name == clip_name]
        if len(specs) != 1:
            raise SystemExit(f"cannot resolve {set_name}/{clip_name}")
        clip = specs[0]
        raw = decode_yuv_clip(
            clip.path, args.frames,
            source_height=clip.source_height, source_width=clip.source_width,
            source_fps=clip.source_fps, fps=args.fps, height=height, width=width,
        )
        frames = to_bcthw((raw.unsqueeze(0).float().to(args.device) / 127.5 - 1.0))
        pts = ladder_for_clip(
            vae, frames, sched, range(1, len(sched) + 1),
            temporal=False, perceptual=perceptual, dists=dists,
        )
        curve = {
            int(p.k_tx): {"bpp": p.rate.nominal_bits_per_pixel,
                          "lpips": p.metrics.lpips,
                          "dists": p.metrics.dists,
                          "t_lpips": p.metrics.t_lpips}
            for p in pts
        }
        for k_tx, meta in sorted(ar_by_k.items()):
            bpp = meta["stats"]["nominal_bpp"]
            ar = meta["ar"]["lpips"]
            tr = interp_lpips(curve, bpp)
            rows.append({
                "set": set_name, "clip": clip_name, "k_tx": k_tx,
                "bpp_ar": bpp, "ar_lpips": ar,
                "zero_same_bpp": meta["zero_suffix"]["lpips"],
                "trunc_matched_bpp": tr,
                "delta_trunc_minus_ar": None if tr is None else tr - ar,
                "curve": curve,
            })
            print(f"[r1] {set_name}/{clip_name[:22]} k{k_tx}: bpp {bpp:.4f} "
                  f"AR {ar:.4f} zero {meta['zero_suffix']['lpips']:.4f} "
                  f"trunc@same {tr:.4f} delta {tr - ar:+.4f}", flush=True)

    # aggregate
    summary = {}
    for k_tx in sorted({r["k_tx"] for r in rows}):
        sub = [r for r in rows if r["k_tx"] == k_tx]
        n = len(sub)
        summary[str(k_tx)] = {
            "clips": n,
            "bpp": sum(r["bpp_ar"] for r in sub) / n,
            "ar_lpips": sum(r["ar_lpips"] for r in sub) / n,
            "zero_same_bpp": sum(r["zero_same_bpp"] for r in sub) / n,
            "trunc_matched_bpp": sum(r["trunc_matched_bpp"] for r in sub) / n,
            "delta_mean": sum(r["delta_trunc_minus_ar"] for r in sub) / n,
            "ar_wins": sum(1 for r in sub if r["delta_trunc_minus_ar"] < 0),
        }
    payload = {"tag": "diagnostic", "e1": str(e1_root),
               "frames": args.frames, "rows": rows, "summary": summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
