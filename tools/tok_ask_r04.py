#!/usr/bin/env python3
"""AR ask r04 (a)+(b): decode stability under duplicated codes, and the copy floor.

Both questions are the **same decode**: frame 0's codes copied to every frame,
then one ``decode(..., temporal=True)`` call (the 3D decoder is causal with no
cache API).  What differs is the readout:

* (a) flicker: ``LPIPS(rec_t, rec_0)`` and ``LPIPS(rec_t, rec_{t-1})``.  If
  both are ~0 the copy is stable and the flicker we see comes from the AR's
  codes, which is what r04's residual channel targets.
* (b) floor: ``LPIPS(rec, gt)`` / ``t-LPIPS`` for the copy-decode baseline.
  "P frames reuse the previous frame's decoded codes" is, in code space, frame
  0's codes for every frame (the copy is transitive).

Clips / shape follow ``docs/groups/ar/TOKENIZER_ASK_r04.md``: UVG HoneyBee /
Bosphorus / Beauty, T=17, 720p (1080p source resized by the shared reader).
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
DEFAULT_CLIPS = "HoneyBee,Bosphorus,Beauty"


def get_args(argv=None):
    p = argparse.ArgumentParser(description="AR ask r04: copy-decode stability + floor")
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True, help="T3-20k package (the r04 pin)")
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--clips", default=DEFAULT_CLIPS,
                   help="comma list of clip-name prefixes (UVG)")
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def copy_codes(codes, frames: int):
    """Every frame gets frame 0's cells (bits included, for provenance)."""
    from wavear.token import ClipCodes

    q = {}
    bits = {}
    for k in range(len(codes.scale_schedule)):
        src_q = codes.q_by_cell[(k, 0)]
        src_b = codes.bits_by_cell[(k, 0)]
        for t in range(frames):
            q[(k, t)] = src_q
            bits[(k, t)] = src_b
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=codes.scale_schedule)


def flicker(rec: torch.Tensor, perceptual) -> dict[str, float]:
    """Mean LPIPS to frame 0 and to the previous frame (t >= 1 pairs)."""
    with torch.no_grad():
        to0 = [float(perceptual(rec[:, :, t : t + 1], rec[:, :, 0:1])) for t in range(1, rec.shape[2])]
        prev = [
            float(perceptual(rec[:, :, t : t + 1], rec[:, :, t - 1 : t]))
            for t in range(1, rec.shape[2])
        ]
    return {
        "lpips_to_frame0_mean": sum(to0) / len(to0),
        "lpips_to_frame0_max": max(to0),
        "lpips_to_prev_mean": sum(prev) / len(prev),
        "lpips_to_prev_max": max(prev),
    }


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_yuv, frames_to_float, parse_yuv_name
    from wavear.tokenizer import load_tokenizer
    from wavear.tok_metrics import Perceptual, recon_metrics, try_dists
    from wavear.tok_vae import (
        decode,
        encode_clip_gop,
        schedule_169,
        sum_codes_from_cells,
        to_bcthw,
    )

    device = torch.device(args.device)
    schedule = schedule_169()
    perceptual = Perceptual(device=device)
    dists = try_dists(device, chunk=2)
    tok = load_tokenizer(
        args.vae, ckpt=args.ckpt, chunk=args.temporal_chunk, device=str(device), amp="bf16"
    )
    vae = tok.vae
    vae.eval()

    root = Path(args.test_root) / "UVG"
    files = sorted(root.glob("*.yuv"))
    wanted = [c.strip() for c in args.clips.split(",") if c.strip()]
    picked = []
    for name in wanted:
        hits = [f for f in files if f.name.lower().startswith(name.lower())]
        if not hits:
            raise SystemExit(f"no UVG clip starting with {name!r} under {root}")
        picked.append(hits[0])

    rows = []
    for path in picked:
        info = parse_yuv_name(str(path))
        raw = decode_yuv(str(path), args.frames, 0, **info)
        frames = to_bcthw(frames_to_float(raw, device=device))
        with torch.no_grad():
            codes, _ = encode_clip_gop(
                vae, frames, schedule, temporal=True, i_period=args.frames
            )
            copied = copy_codes(codes, args.frames)
            summed = sum_codes_from_cells(copied)
            rec = decode(vae, summed, temporal=True)
            metrics = recon_metrics(
                frames, rec, perceptual=perceptual, dists=dists
            ).as_dict()
            flick = flicker(rec, perceptual)
            i_lpips = float(perceptual(rec[:, :, 0:1], frames[:, :, 0:1]))
            p_lpips = float(perceptual(rec[:, :, 1:], frames[:, :, 1:]))
            p_t_lpips = (
                float(perceptual.temporal(frames[:, :, 1:], rec[:, :, 1:]))
                if frames.shape[2] > 2
                else None
            )
        rows.append(
            {
                "clip": path.name,
                "source": info,
                "frames": int(frames.shape[2]),
                "copy_floor": metrics,          # (b): LPIPS / t-LPIPS / PSNR vs GT
                "i_frame": {"lpips": i_lpips},  # the copy floor is ~ the I quality
                "p_frames_only": {"lpips": p_lpips, "t_lpips": p_t_lpips},
                "stability": flick,             # (a): flicker under duplicated codes
            }
        )
        print(
            f"[ask] {path.name}: copy LPIPS={metrics['lpips']:.5f} "
            f"t-LPIPS={metrics['t_lpips']:.5f} | to0={flick['lpips_to_frame0_mean']:.5f} "
            f"to_prev={flick['lpips_to_prev_mean']:.5f}",
            flush=True,
        )

    payload = {
        "ckpt": args.ckpt,
        "frames": args.frames,
        "decode": "duplicated frame-0 codes, temporal=True, one call",
        "note": "(a) stability = LPIPS to frame 0 / to previous frame under "
                "duplicated codes; (b) copy_floor = LPIPS/t-LPIPS vs GT. "
                "i_period=frames so frame 0 is the only I anchor.",
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nclip\tLPIPS(copy)\tt-LPIPS(copy)\tto_prev\tto_frame0")
    for row in rows:
        print(
            f"{row['clip'].split('_')[0]}\t{row['copy_floor']['lpips']:.4f}\t"
            f"{row['copy_floor']['t_lpips']:.4f}\t"
            f"{row['stability']['lpips_to_prev_mean']:.4f}\t"
            f"{row['stability']['lpips_to_frame0_mean']:.4f}"
        )
    print(f"[ask] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
