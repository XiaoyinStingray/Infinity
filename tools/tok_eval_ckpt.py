#!/usr/bin/env python3
"""Paired 2D-vs-3D tokenizer eval on the same val clips / windows.

Both sides decode from **bits** (no encoder tensors reach the decoder).  Use
``--frames 2`` on a 24 GB debug GPU (the 3D T=8 eval does not fit) and
``--frames 8`` on an A800 for the final gate.

Example (1250-step checkpoint, 8 val clips, 2-frame windows):
    python tools/tok_eval_ckpt.py --vae <vae.pth> \
      --ckpt .../t3_v1/r03/ckpt_step1250.pth \
      --split .../progvc720_split.json --clips 8 --frames 2 \
      --out .../tokenizer/t3_v1/r03/eval_1250.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--clips", type=int, default=8)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_inflate import build_vae_3d, inflate_args, load_inflated, set_temporal_chunk
    from wavear.tok_metrics import Perceptual, mean_metrics, recon_metrics, try_dists
    from wavear.tok_vae import (
        bits_to_q,
        decode,
        encode_clip,
        load_vae_2d,
        schedule_169,
        sum_codes_from_cells,
        to_bcthw,
    )
    from wavear.tok_train import eval_clip

    device = torch.device(args.device)
    schedule = schedule_169()
    split = load_split(args.split)
    clips = list(split["val"])[: args.clips]
    perceptual = Perceptual(device=device)
    dists = try_dists(device)

    vae2d, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae2d.to(device).eval()
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=False).to(device)
    load_inflated(vae2d, vae3d)
    set_temporal_chunk(vae3d, args.temporal_chunk)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vae3d.load_state_dict(blob["model"], strict=True)
    vae3d.eval()

    rows = []
    for i, clip in enumerate(clips):
        raw = decode_clip(clip, args.frames, args.start, seek=args.start > 0)
        frames = to_bcthw(frames_to_float(raw, device=device))
        with torch.no_grad():
            codes2, _ = encode_clip(vae2d, frames, schedule, temporal=False)
            q2 = bits_to_q(codes2, vae2d)
            summed2 = sum_codes_from_cells(q2)
            recon2 = decode(vae2d, summed2, temporal=False)
            m2 = recon_metrics(frames, recon2, perceptual=perceptual, dists=dists)
            m3 = eval_clip(
                vae3d,
                frames,
                schedule,
                i_period=args.frames,
                perceptual=perceptual,
                dists=dists,
            )
        rows.append(
            {
                "clip": clip,
                "two_d": m2.as_dict(),
                "three_d": {k: m3[k] for k in ("lpips", "dists", "psnr", "t_lpips")},
            }
        )
        print(f"[{i + 1}/{len(clips)}] {Path(clip).name}", flush=True)

    s2 = mean_metrics([r["two_d"] for r in rows])
    s3 = mean_metrics([r["three_d"] for r in rows])
    delta = {
        k: (None if s2[k] is None or s3[k] is None else s3[k] - s2[k])
        for k in ("lpips", "dists", "psnr", "t_lpips")
    }
    payload = {
        "ckpt": args.ckpt,
        "step": blob.get("step"),
        "clips": len(rows),
        "frames": args.frames,
        "start": args.start,
        "two_d": s2,
        "three_d": s3,
        "delta_3d_minus_2d": delta,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
