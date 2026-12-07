#!/usr/bin/env python3
"""T1: VAE-only rate ladder on frozen val clips (PLAN §3.2).

Truncates the multi-scale residual at ``k_tx`` and reports nominal bits vs
LPIPS / DISTS / PSNR.  Not a codec R-D point (no AR completion), and
``nominal_bits`` is not bpp.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--split", required=True)
    p.add_argument("--split-key", default="val", choices=("train", "val"))
    p.add_argument("--max-clips", type=int, default=200)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--k-tx", default="1,3,5,7,9,11,13")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--dists", action="store_true")
    p.add_argument("--out", default="exp/tok_t1/ladder.json")
    p.add_argument("--csv", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_ladder import aggregate_ladder, check_k_txs, ladder_for_clip
    from wavear.tok_metrics import Perceptual, Dists
    from wavear.tok_vae import load_vae_2d, schedule_169, to_bcthw

    split = load_split(args.split)
    clips = list(split[args.split_key])[: args.max_clips]
    if not clips:
        raise SystemExit(f"split has no {args.split_key} clips")
    k_txs = check_k_txs(
        [int(x) for x in args.k_tx.split(",") if x.strip()], len(schedule_169())
    )

    vae, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    schedule = schedule_169()
    perceptual = Perceptual(device=args.device) if args.lpips else None
    dists = Dists(device=args.device) if args.dists else None

    rows = []
    for i, clip in enumerate(clips):
        raw = decode_clip(clip, args.frames, args.start, seek=args.start > 0)
        frames = to_bcthw(frames_to_float(raw, device=args.device))
        rows.extend(
            ladder_for_clip(
                vae,
                frames,
                schedule,
                k_txs,
                temporal=False,
                perceptual=perceptual,
                dists=dists,
            )
        )
        print(f"[{i + 1}/{len(clips)}] {os.path.basename(clip)}", flush=True)

    agg = aggregate_ladder(rows)
    payload = {
        "gate": "T1",
        "vae": args.vae,
        "split": args.split,
        "split_key": args.split_key,
        "clips": len(clips),
        "frames": args.frames,
        "start": args.start,
        "k_txs": list(k_txs),
        "lpips": bool(args.lpips),
        "dists": bool(args.dists),
        "by_k_tx": agg,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv:
        _write_csv(Path(args.csv), agg)
    print(json.dumps(agg, indent=2))
    return 0


def _write_csv(path: Path, agg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "k_tx", "clips", "nominal_bits", "nominal_bits_per_pixel", "raw_bytes",
        "lpips", "dists", "psnr", "t_lpips",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in agg.values():
            writer.writerow({key: row.get(key) for key in fields})


if __name__ == "__main__":
    raise SystemExit(main())
