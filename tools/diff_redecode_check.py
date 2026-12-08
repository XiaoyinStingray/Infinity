#!/usr/bin/env python3
"""Debug check: re-decode an existing ``stream.war2`` with the fixed eval.

Purpose.  ``wavear.eval.decode_stream`` fed *every* already-decoded cell of the
frame as the state input, so cell 0 lost its SOS and coarser cells saw finer
scale codes (self-inclusion + future-scale leakage).  The only artefact built
with that bug is ``ar/_debug/eval_smoke_1M`` (ckpt250, Beauty, 17 frames, k_tx=4).

The **stream is unaffected** (encoding only packs the transmitted bits), so
re-decoding it quantifies the bug's effect on the picture with no new 2B run:

```text
old recon  = stream decoded with b20c1a8 (buggy state)
new recon  = same stream decoded with the current code
delta      = |old - new| and LPIPS(old, new)      -> pure state-bug effect
lpips_gt   = LPIPS(old, gt) vs LPIPS(new, gt)      -> what E1 would have reported
```

Everything read from the stream header (frames / k_tx / i_period / H / W), so
this cannot silently use the wrong plan.

    python tools/diff_redecode_check.py --model-args wavear/pbs/model_args_2b.json \
        --ckpt .../ckpt_step250.pth \
        --stream .../eval_smoke_1M/stream.war2 \
        --old-recon .../eval_smoke_1M/recon.pt \
        --clip /gdata1/zhaojy/datasets/test/UVG/Beauty_...yuv --out ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def get_args(argv=None):
    p = argparse.ArgumentParser(description="re-decode a saved stream (debug)")
    p.add_argument("--model-args", default="wavear/pbs/model_args_2b.json")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--stream", required=True)
    p.add_argument("--old-recon", required=True)
    p.add_argument("--clip", required=True, help="YUV source, same as the smoke used")
    p.add_argument("--source-fps", type=float, default=120.0)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--pn", default="1M")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch

    from wavear.eval import decode_stream, load_clip
    from wavear.infinity_trunk import (
        TemporalInfinity,
        load_infinity_checkpoint,
        load_new_parameters,
        load_vae,
        null_label,
        prepare_text,
    )
    from wavear.ip import IPPlan
    from wavear.protocol import Bitstream
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.tok_metrics import Perceptual, recon_metrics

    register_169()
    raw = Path(args.stream).read_bytes()
    header = Bitstream.from_bytes(raw).header
    print(
        f"[redecode] stream: {header.frames}f k_tx={header.k_tx} "
        f"i_period={header.i_period} {header.height}x{header.width} "
        f"scales={header.scales}",
        flush=True,
    )

    model_args = json.loads(open(args.model_args).read())
    vae = load_vae(model_args["vae_path"], model_args.get("vae_type", 32))
    model = load_infinity_checkpoint(
        vae,
        model_args["model_path"],
        model_type=model_args.get("model_type", "infinity_2b"),
        pn=args.pn,
        bf16=bool(model_args.get("bf16", 1)),
    )
    from wavear.grid import Grid, Scale

    ladder = scales_for(args.pn, H_DIV_W_169)
    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
        frames=header.frames,
    )
    plan = IPPlan(
        frames=grid.frames,
        num_scales=grid.num_scales,
        k_tx=header.k_tx,
        i_period=header.i_period,
    )
    temporal = TemporalInfinity(model, grid=grid, plan=plan).to("cuda")
    print(f"[redecode] milestone: {load_new_parameters(temporal, args.ckpt)}", flush=True)
    text = prepare_text(model, null_label(model, 1))

    result = decode_stream(
        raw, model=model, vae=vae, text=text, grid=grid, temporal=temporal
    )
    new = result.recon
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new.cpu(), Path(args.out).parent / "new_recon.pt")  # cheap rerun insurance
    old = torch.load(args.old_recon, map_location="cpu", weights_only=False).float().cuda()
    if old.shape != new.shape:
        raise SystemExit(f"old recon {tuple(old.shape)} != new {tuple(new.shape)}")

    gt, load_meta = None, None
    from wavear.diff.testset import parse_size

    clip_path = Path(args.clip)
    src_h, src_w = parse_size(clip_path.name)
    gt, load_meta = load_clip(
        str(clip_path),
        height=src_h,
        width=src_w,
        frames=header.frames,
        source_fps=args.source_fps,
        fps=args.fps,
        out_height=header.height,
        out_width=header.width,
    )
    gt = gt.permute(0, 2, 1, 3, 4).contiguous()  # (B,T,3,H,W) -> (B,3,T,H,W)

    perceptual = Perceptual(device="cuda")

    # Bracket on the same clip: zero-suffix (no information in the fine scales)
    # and the frozen-VAE ceiling.  Without them a lone AR number cannot be read:
    # an AR that is worse than "zero" is not a headroom statement.
    from wavear import tok_vae
    from wavear.token import scale_schedule

    with torch.no_grad():
        codes_gt, _ = tok_vae.encode_clip(
            vae, gt, scale_schedule(grid), temporal=False
        )
        zero = tok_vae.decode(
            vae, tok_vae.sum_codes_from_cells(codes_gt, k_tx=header.k_tx), temporal=False
        )
        full = tok_vae.decode(
            vae, tok_vae.sum_codes_from_cells(codes_gt), temporal=False
        )

    def per_frame(rec):
        return [
            float(perceptual(gt[:, :, t : t + 1], rec[:, :, t : t + 1]))
            for t in range(gt.shape[2])
        ]

    delta = (new - old).abs()
    rows = {
        "recon_l1_old_vs_new": float(delta.mean()),
        "per_frame_l1": delta.mean(dim=(0, 1, 3, 4)).tolist(),
        "lpips_old_vs_new": float(perceptual(old, new)),
        "old_vs_gt": recon_metrics(gt, old, perceptual=perceptual).as_dict(),
        "new_vs_gt": recon_metrics(gt, new, perceptual=perceptual).as_dict(),
        "bracket": {
            "zero_suffix": recon_metrics(gt, zero, perceptual=perceptual).as_dict(),
            "ar": recon_metrics(gt, new, perceptual=perceptual).as_dict(),
            "ceiling": recon_metrics(gt, full, perceptual=perceptual).as_dict(),
        },
        "per_frame_lpips": {
            "ar": per_frame(new),
            "zero_suffix": per_frame(zero),
            "ceiling": per_frame(full),
        },
        "i_frames": [t for t, flag in enumerate(header.i_flags) if flag],
        "stats": result.stats,
        "load_meta": load_meta,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
