#!/usr/bin/env python3
"""How static is the content, in *code* space?  (T3.5 motivation measurement)

The AR's low-rate regime is "transmit the coarse prefix, let the AR fill the
rest"; when the content is static the AR predicts the previous frame almost
exactly, so the decoder receives a near-identical code set.  That is exactly the
input on which the 3D decoder drifts.  This tool measures, per clip and per
scale, how much the bits change between adjacent frames:

    flip_k(t) = fraction of bits that differ at scale k between t-1 and t

Aggregates reported per set and per transmitted-prefix width ``k_tx``:

* ``mean_flip``  - average over frames (lower = more static)
* ``frames_<x>`` - share of P frames with ``flip <= x`` (x = 0, 0.01, 0.05, 0.1)
* ``identical``   - share of P frames whose whole code set repeats bit-exactly

Encode only: no decoder, no LPIPS, so this is cheap and deterministic.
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
DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"
SET_DIRS = {"HEVC-B": ("HEVC", "B"), "UVG": ("UVG",)}


def get_args(argv=None):
    p = argparse.ArgumentParser(description="adjacent-frame code similarity")
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True, help="tokenizer package (r07)")
    p.add_argument("--split", default=None, help="progvc720 split -> val clips")
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--sets", default="UVG,HEVC-B")
    p.add_argument("--val-clips", type=int, default=8)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _clip_frames(path: str, frames: int, device, *, yuv: bool):
    from wavear.data import decode_clip, decode_yuv, frames_to_float, parse_yuv_name
    from wavear.tok_vae import to_bcthw

    if yuv:
        info = parse_yuv_name(path)
        raw = decode_yuv(path, frames, 0, **info)
    else:
        raw = decode_clip(path, frames)
    return to_bcthw(frames_to_float(raw, device=device))


def _flip_profile(codes, num_scales: int) -> list[dict]:
    """Per P frame: flip fraction per scale and over the whole set."""
    frames = sorted({t for _, t in codes.q_by_cell})
    rows = []
    for t in frames[1:]:
        per_scale = []
        any_diff = 0
        total = 0
        for k in range(num_scales):
            a = codes.bits_by_cell[(k, t)]
            b = codes.bits_by_cell[(k, t - 1)]
            diff = int((a != b).sum())
            n = int(a.numel())
            per_scale.append(diff / max(n, 1))
            any_diff += diff
            total += n
        rows.append(
            {
                "t": t,
                "flip_all": any_diff / max(total, 1),
                "flip_by_scale": per_scale,
            }
        )
    return rows


def _aggregate(rows: list[dict], k_tx: int) -> dict:
    if not rows:
        return {}
    flips = [sum(r["flip_by_scale"][:k_tx]) / k_tx for r in rows]
    n = len(flips)
    return {
        "frames": n,
        "mean_flip_prefix": sum(flips) / n,
        "mean_flip_all": sum(r["flip_all"] for r in rows) / n,
        "frames_eq0": sum(1 for f in flips if f == 0.0) / n,
        "frames_le001": sum(1 for f in flips if f <= 0.01) / n,
        "frames_le005": sum(1 for f in flips if f <= 0.05) / n,
        "frames_le010": sum(1 for f in flips if f <= 0.10) / n,
    }


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import load_split
    from wavear.tokenizer import load_tokenizer
    from wavear.tok_vae import encode_clip_gop, schedule_169

    device = torch.device(args.device)
    schedule = schedule_169()
    num_scales = len(schedule)
    tok = load_tokenizer(
        args.vae, ckpt=args.ckpt, chunk=args.temporal_chunk, device=str(device), amp="bf16"
    )
    tok.vae.eval()

    sets: dict[str, list[tuple[str, torch.Tensor]]] = {}
    if args.split:
        split = load_split(args.split)
        sets["val"] = [
            (p, _clip_frames(p, args.frames, device, yuv=False))
            for p in split["val"][: args.val_clips]
        ]
    root = Path(args.test_root)
    for name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        if name not in SET_DIRS:
            raise SystemExit(f"unknown set {name!r}; expected {tuple(SET_DIRS)}")
        files = sorted(root.joinpath(*SET_DIRS[name]).glob("*.yuv"))
        if not files:
            raise SystemExit(f"no .yuv under {root.joinpath(*SET_DIRS[name])}")
        sets[name] = [
            (p.name, _clip_frames(str(p), args.frames, device, yuv=True)) for p in files
        ]

    payload = {
        "ckpt": args.ckpt,
        "frames": args.frames,
        "definition": "flip_k(t) = share of bits differing at scale k between "
                      "t-1 and t; prefix = mean over scales < k_tx",
        "sets": {},
    }
    for name, clips in sets.items():
        per_clip = {}
        all_rows: list[dict] = []
        for clip_name, frames in clips:
            with torch.no_grad():
                codes, _ = encode_clip_gop(
                    tok.vae, frames, schedule, temporal=True, i_period=args.frames
                )
            rows = _flip_profile(codes, num_scales)
            all_rows.extend(rows)
            per_clip[clip_name] = {
                f"k{k}": round(_aggregate(rows, k)["mean_flip_prefix"], 4)
                for k in (4, 8, 13)
            }
        payload["sets"][name] = {
            "clips": len(clips),
            "mean_flip_all": sum(r["flip_all"] for r in all_rows) / len(all_rows),
            "per_k": {f"k{k}": _aggregate(all_rows, k) for k in (4, 8, 13)},
            "per_clip_mean_flip": per_clip,
        }
        print(f"[stats] {name}: " + json.dumps(payload["sets"][name]["per_k"], sort_keys=True))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[stats] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
