#!/usr/bin/env python3
"""D0b: why is the test-set VAE ceiling ~2x the val ceiling?

D0 (`diffusion/e0_headroom/r01`) measured the frozen-VAE ceiling at
``k_tx = 13`` on HEVC-B + UVG: **LPIPS 0.0648**.  The tokenizer's T1 ladder on
progvc720 val gives **0.0301** with the same VAE and the same code path.  A 2x
gap would change every headroom number, so it has to be attributed before it is
used.

Three candidate causes:

```text
H1 content    UVG / HEVC-B are pristine 1080p; progvc720 is re-encoded 720p.
H2 protocol   1080 -> 720 bicubic downscale injects detail/ringing the VAE
              cannot represent at 0.38 bpp.
H3 pipeline   colour matrix / range / fps filter of the raw-YUV reader.
```

The script separates them on the **same VAE, same metrics, same T=33**:

```text
val  native : progvc720 mp4, scale to 720 (identical to T1: should be ~0.030)
val  filter : progvc720 mp4, fps=16 then scale (isolates the fps filter)
val  updown : progvc720 mp4, 720 -> 1080 -> 720 (isolates the downscale)
test      : HEVC-B / UVG raw YUV, fps=16 + 720 (the D0 path)
test_blur : same, plus gblur sigma=1 (isolates "test is just sharper")
```

Reading it:

- ``native ~= filter`` -> the fps filter is innocent.
- ``updown ~= test``   -> H2 (protocol) is the cause.
- ``test_blur ~= val`` -> H1 (content sharpness) is the cause.
- ``native != 0.030``  -> H3: the shared code path disagrees with T1.

All numbers here are ``[diagnostic]`` (full code-sum, no AR, no entropy coder).

Usage:
    python tools/diff_ceiling_check.py --split <split.json> --test-root <dir> \
        --max-clips 3 --frames 33 --lpips --dists \
        --out exp/diffusion/e0_headroom/r02/ceiling.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)

VAL_VARIANTS = {
    "native": "scale=1280:720:flags=bicubic,setsar=1",
    "filter": "fps=16,scale=1280:720:flags=bicubic,setsar=1",
    "updown": (
        "scale=1920:1080:flags=bicubic,fps=16,"
        "scale=1280:720:flags=bicubic,setsar=1"
    ),
}
TEST_VARIANTS = {
    "test": "fps=16,scale=1280:720:flags=bicubic,setsar=1",
    "test_blur": "fps=16,scale=1280:720:flags=bicubic,gblur=sigma=1.0,setsar=1",
}


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="D0b ceiling-gap attribution")
    parser.add_argument("--vae", default=DEFAULT_VAE)
    parser.add_argument("--split", default=(
        "/gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json"
    ))
    parser.add_argument("--test-root", default="/gdata1/zhaojy/datasets/test")
    parser.add_argument("--sets", default="hevc_b,uvg")
    parser.add_argument("--max-clips", type=int, default=3, help="per set")
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--dists", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    return parser.parse_args(argv)


def sharpness(frames):
    """Mean per-frame Laplacian variance of the luma channel (``[-1,1]`` RGB)."""
    import torch.nn.functional as F

    luma = (
        0.299 * frames[:, 0] + 0.587 * frames[:, 1] + 0.114 * frames[:, 2]
    )  # (B,T,H,W)
    b, t, h, w = luma.shape
    kernel = luma.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    response = F.conv2d(
        luma.reshape(b * t, 1, h, w), kernel.view(1, 1, 3, 3), padding=1
    )
    return float(response.reshape(b, t, h, w).var(dim=(2, 3)).mean())


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch

    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.diff.testset import collect, decode_filtered
    from wavear.tok_metrics import Dists, Perceptual, recon_metrics
    from wavear.tok_vae import (
        decode,
        encode_clip,
        load_vae_2d,
        schedule_169,
        sum_codes_from_cells,
        to_bcthw,
    )

    schedule = schedule_169()
    vae, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device) if args.lpips else None
    dists = Dists(device=args.device) if args.dists else None

    val_clips = load_split(args.split)["val"][: args.max_clips]
    test_clips = collect(
        args.test_root,
        tuple(part for part in args.sets.split(",") if part.strip()),
        max_clips=args.max_clips,
    )

    rows = []

    def evaluate(tag, set_name, name, gt_frames):
        frames = to_bcthw(frames_to_float(gt_frames, device=args.device))
        with torch.no_grad():
            codes, latents = encode_clip(vae, frames, schedule, temporal=False)
            summed = sum_codes_from_cells(codes)
            recon = decode(vae, summed, temporal=False)
            metrics = recon_metrics(frames, recon, perceptual=perceptual, dists=dists)
        row = {
            "set": set_name,
            "clip": name,
            "variant": tag,
            "lpips": metrics.lpips,
            "dists": metrics.dists,
            "psnr": metrics.psnr,
            "t_lpips": metrics.t_lpips,
            "sharp_gt": sharpness(frames),
            "sharp_rec": sharpness(recon),
            "latent_abs": float(latents.abs().mean()),
            "codesum_abs": float(summed.abs().mean()),
        }
        rows.append(row)
        print(
            f"[{set_name}/{tag}] {name}: LPIPS={row['lpips']:.4f} "
            f"DISTS={row['dists']:.4f} sharp={row['sharp_gt']:.1f} "
            f"|z|={row['latent_abs']:.3f} |c|={row['codesum_abs']:.3f}",
            flush=True,
        )

    for clip in val_clips:
        evaluate(
            "native", "progvc720_val", Path(clip).stem,
            decode_clip(clip, args.frames, 0, ffmpeg=args.ffmpeg),
        )
        for tag in ("filter", "updown"):
            evaluate(
                tag, "progvc720_val", Path(clip).stem,
                decode_filtered(
                    clip, args.frames, vf=VAL_VARIANTS[tag], ffmpeg=args.ffmpeg
                ),
            )

    for clip in test_clips:
        raw = (
            clip.source_height,
            clip.source_width,
            clip.source_fps,
        )
        for tag, vf in TEST_VARIANTS.items():
            evaluate(
                tag, clip.set_name, clip.name,
                decode_filtered(clip.path, args.frames, vf=vf, raw=raw,
                                ffmpeg=args.ffmpeg),
            )

    summary: dict[str, dict[str, float]] = {}
    for row in rows:
        key = f"{row['set']}/{row['variant']}"
        bucket = summary.setdefault(key, {})
        for field in ("lpips", "dists", "t_lpips", "sharp_gt", "latent_abs"):
            value = row.get(field)
            if value is not None:
                bucket.setdefault(field, [])
                bucket[field] = bucket[field] + [float(value)]  # type: ignore[operator]
    summary = {
        key: {f: sum(v) / len(v) for f, v in fields.items()}
        for key, fields in summary.items()
    }

    payload = {
        "gate": "E0-ceiling-gap",
        "tag": "diagnostic",
        "vae": args.vae,
        "clips": {"val": len(val_clips), "test": len(test_clips)},
        "frames": args.frames,
        "protocol": {
            "val": VAL_VARIANTS,
            "test": TEST_VARIANTS,
        },
        "summary": summary,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
