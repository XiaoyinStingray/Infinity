#!/usr/bin/env python3
"""T2: adjacent-frame jitter / temporal redundancy on the frozen 2D VAE.

Reports per-scale flip rate, ``H(b_t)``, ``H(b_t | b_{t-1})``, redundancy and a
previous-frame delta-code estimate.  Counts are additive, so several shards can
be merged exactly with ``--merge``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--split", default=None)
    p.add_argument("--split-key", default="train", choices=("train", "val"))
    p.add_argument("--max-clips", type=int, default=200)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--start-mode", choices=("first", "random"), default="first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="exp/tok_t2/jitter.json")
    p.add_argument("--merge", nargs="*", default=None, help="shard JSONs to merge")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_jitter import JitterAccumulator, accumulate_clip, merge_state_dicts, summary
    from wavear.tok_vae import encode_clip, load_vae_2d, schedule_169, to_bcthw

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    schedule = schedule_169()
    tokens = [h * w for _, h, w in schedule]
    dim = 32

    if args.merge:
        states = []
        for path in args.merge:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if "state" not in data:
                raise SystemExit(f"{path}: no 'state' (not a shard file)")
            states.append(data["state"])
        acc = merge_state_dicts(states)
        payload = {"gate": "T2", "merged_from": args.merge, "summary": summary(acc)}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if not args.split:
        raise SystemExit("--split is required unless --merge is used")
    split = load_split(args.split)
    clips = list(split[args.split_key])[args.shard :: max(args.num_shards, 1)][: args.max_clips]
    if not clips:
        raise SystemExit(f"no clips for shard {args.shard}/{args.num_shards}")

    vae, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()

    acc = JitterAccumulator(tokens, dim=dim)
    partial = out.with_suffix(".partial.json")
    for i, clip in enumerate(clips):
        if args.start_mode == "random":
            rng = np.random.default_rng(args.seed + i)
            start = int(rng.integers(0, max(81 - args.frames, 1)))
        else:
            start = 0
        raw = decode_clip(clip, args.frames, start, seek=start > 0)
        frames = to_bcthw(frames_to_float(raw, device=args.device))
        with torch.no_grad():
            codes, _ = encode_clip(vae, frames, schedule, temporal=False)
        accumulate_clip(acc, codes)
        if args.save_every and (i + 1) % args.save_every == 0:
            partial.write_text(json.dumps({"state": acc.state_dict()}), encoding="utf-8")
            print(f"[{i + 1}/{len(clips)}] partial -> {partial}", flush=True)
        elif (i + 1) % 10 == 0 or i + 1 == len(clips):
            print(f"[{i + 1}/{len(clips)}] {os.path.basename(clip)}", flush=True)

    payload = {
        "gate": "T2",
        "vae": args.vae,
        "split": args.split,
        "split_key": args.split_key,
        "clips": len(clips),
        "frames": args.frames,
        "start_mode": args.start_mode,
        "seed": args.seed,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "state": acc.state_dict(),
        "summary": summary(acc),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
