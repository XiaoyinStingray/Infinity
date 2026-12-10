"""T3 pin diagnostics: T=1 drift + I-frame (zero-shot) check (PLAN_r03 §2.5).

Two questions, one run, no 2B needed:

1. **T=1 drift**: how far is the fine-tuned inflated VAE from the stock 2D VAE on
   a single frame (``bit_flip_frac``, ``q_max_rel``, decode PSNR/LPIPS)?
2. **I-frame zero-shot**: the AR's I frame transmits *every* cell, so its
   reconstruction is the tokenizer's decode of the transmitted bits -- the 2B
   head cannot change it.  Hence the I-frame LPIPS delta is exactly the T=1
   decode delta above, and that is what the gate (``|dLPIPS| <= 0.002``) reads.

Both are diagnostics: they set the width of the P-only input adapter and decide
whether I-frame calibration is needed; they do not block r03 on their own.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .data import ClipSampler, decode_clip, load_split
from .resolution import H_DIV_W_169, register_169
from .tokenizer import load_tokenizer, save_inflated_package
from .tok_vae import schedule_for, sum_codes


def _sum(codes, schedule, t: int = 0) -> torch.Tensor:
    q_list = [[codes.q_by_cell[(k, t)] for k in range(len(schedule))]]
    return sum_codes(q_list, schedule)


def compare_codes(a, b, codebook_scale: float = 1.0) -> dict:
    flips = 0
    total = 0
    max_q = 0.0
    for cell in a.bits_by_cell:
        ba, bb = a.bits_by_cell[cell], b.bits_by_cell[cell]
        flips += int((ba != bb).sum())
        total += ba.numel()
        dq = (a.q_by_cell[cell] - b.q_by_cell[cell]).abs()
        max_q = max(max_q, float(dq.max()))
    return {
        "bit_flip_frac": flips / max(total, 1),
        "q_max": max_q,
        # a bit flip moves a coordinate by 2 * codebook_scale, so this reads
        # "how many code units" the two encoders disagree by
        "q_max_code_units": max_q / max(codebook_scale, 1e-12),
        "bits_compared": total,
    }


def main(argv=None) -> int:  # pragma: no cover - cluster only (needs the VAE)
    parser = argparse.ArgumentParser(description="T3 T=1 drift + I-frame diagnostic")
    parser.add_argument("--vae-path", required=True, help="stock 2D VAE checkpoint")
    parser.add_argument("--t3-ckpt", default=None, help="T3 package ckpt (empty -> dev only)")
    parser.add_argument("--build-fake-ckpt", default=None,
                        help="DEV: build the inflated (un-finetuned) package here and use it")
    parser.add_argument("--split", required=True)
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    register_169()
    # per-frame tokenizer schedule: t == 1 at every scale (PLAN §0.3)
    schedule = schedule_for(H_DIV_W_169, 13)
    split = load_split(args.split) if os.path.exists(args.split) else None
    if split is None:
        raise FileNotFoundError(args.split)

    from .eval_metrics import Lpips, psnr_per_frame

    tok2d = load_tokenizer(args.vae_path, vae_type=32, ckpt=None, device="cuda")
    ckpt = args.t3_ckpt
    if args.build_fake_ckpt:
        ckpt = save_inflated_package(args.vae_path, args.build_fake_ckpt)
        print(f"[drift] DEV fake package: {ckpt}")
    if not ckpt:
        raise SystemExit("--t3-ckpt or --build-fake-ckpt is required")
    tok3d = load_tokenizer(args.vae_path, vae_type=32, ckpt=ckpt, device="cuda")
    lpips = Lpips(device="cuda")

    sampler = ClipSampler(split, "val", frames=1, seed=0)
    rows = []
    with torch.no_grad():
        for clip in list(sampler.clips)[: args.clips]:
            # progvc720 is mp4 (1280x720 / 16 fps): decode_clip is the one reader
            frames = decode_clip(
                clip, 1, 0, ffmpeg=args.ffmpeg,
                height=args.height, width=args.width,
            )  # (T,3,H,W) uint8
            gt = (frames.float() / 127.5 - 1.0).permute(1, 0, 2, 3).unsqueeze(0).cuda()
            # metrics want (B,3,T,H,W); tokenizer.encode wants (B,T,3,H,W)
            pixels = gt.permute(0, 2, 1, 3, 4).contiguous()

            codes2d = tok2d.encode(pixels, schedule)
            codes3d = tok3d.encode(pixels, schedule)
            recon2d = tok2d.decode(_sum(codes2d, schedule))
            recon3d = tok3d.decode(_sum(codes3d, schedule))

            row = {
                "clip": os.path.basename(clip),
                **compare_codes(
                    codes2d, codes3d,
                    codebook_scale=float(getattr(tok2d.vae.quantizer.lfq, "codebook_scale", 1.0)),
                ),
                "psnr_2d": float(psnr_per_frame(recon2d, gt).mean()),
                "psnr_3d": float(psnr_per_frame(recon3d, gt).mean()),
                "lpips_2d": float(lpips(recon2d, gt).mean()),
                "lpips_3d": float(lpips(recon3d, gt).mean()),
                "pixel_max": float((recon3d - recon2d).abs().max()),
                "pixel_mean": float((recon3d - recon2d).abs().mean()),
            }
            row["d_lpips"] = row["lpips_3d"] - row["lpips_2d"]
            row["d_psnr"] = row["psnr_3d"] - row["psnr_2d"]
            rows.append(row)
            print(json.dumps(row, sort_keys=True))

    means = {
        key: sum(r[key] for r in rows) / len(rows)
        for key in (
            "bit_flip_frac", "q_max_code_units", "d_lpips", "d_psnr",
            "lpips_2d", "lpips_3d", "psnr_2d", "psnr_3d", "pixel_mean",
        )
    }
    summary = {
        "t3_ckpt": ckpt,
        "tokenizer": tok3d.describe(),
        "clips": args.clips,
        "frames": 1,
        "height": args.height,
        "width": args.width,
        "mean": means,
        "i_frame_gate": {
            # one-sided on purpose: the contract is "not worse than the 2D image
            # codec".  A negative d_lpips (T3 better) is a pass and simply means
            # the I-only ceiling moved, so r01/r02 k13 numbers are not comparable.
            "threshold_worse_d_lpips": 0.002,
            "pass": means["d_lpips"] <= 0.002,
            "direction": "T3 better" if means["d_lpips"] < 0 else "T3 worse",
            "note": "I frames transmit every cell, so the AR cannot change their "
                    "reconstruction: d_lpips is the tokenizer's T=1 drift",
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("[drift] " + json.dumps(means, sort_keys=True))
    print(f"[drift] wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
