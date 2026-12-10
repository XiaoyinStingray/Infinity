#!/usr/bin/env python3
"""E1 extraction: AR-only decode points on the test set, one process, one model.

Why one process: loading the frozen 2B + the milestone costs ~2 min; doing it
once for 6 clips x 3 k_tx is the difference between fitting the 2 h A800 budget
and blowing it.  The clip is VAE-encoded **once** as well, so every `k_tx` of a
clip shares exactly the same transmitted codes.

Per (clip, k_tx) it writes the same artefacts as ``wavear.eval`` plus metrics:

```text
<out>/<set>/<clip>/codes_gt.pt        # encoder-side GT q, diagnostic only
<out>/<set>/<clip>/k<k_tx>/stream.war2
<out>/<set>/<clip>/k<k_tx>/recon.pt    # (1,3,T,H,W) in [-1,1], from the stream
<out>/<set>/<clip>/k<k_tx>/cells.pt    # decoder-side q/bits (no GT)
<out>/<set>/<clip>/k<k_tx>/uncertainty.pt
<out>/<set>/<clip>/k<k_tx>/metrics.json
<out>/<set>/<clip>/k<k_tx>/meta.json
```

``metrics.json`` carries three rows on the same GT pixels:

```text
ar      the stream (I + transmitted P + argmax suffix)   [codec-ish]
zero    sum_codes(k_tx=k_tx): no suffix information       [diagnostic]
full    sum_codes(k_tx=K):    frozen-VAE ceiling          [diagnostic]
```

so every AR point is bracketed per clip instead of compared to a set average.

Usage (inside the PBS container, venv has lpips/DISTS):

    python tools/diff_ar_extract.py --model-args wavear/pbs/model_args_2b.json \
        --ckpt .../ckpt_step1000.pth --frames 17 --i-period 33 --k-tx 4,6,8 \
        --clips hevc_b:BasketballDrive,BQTerrace,Cactus uvg:Beauty,Bosphorus,HoneyBee \
        --out /gdata1/zhaojy/exp/ProjectInfinity/diffusion/e1_arprofile/r01
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"
DEFAULT_FFMPEG = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="E1 AR-only extraction")
    parser.add_argument("--model-args", default="wavear/pbs/model_args_2b.json")
    parser.add_argument("--ckpt", default=None,
                        help="milestone (new params only); not needed with --random")
    parser.add_argument("--pn", default="1M")
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--i-period", type=int, default=33,
                        help="must be the checkpoint's GOP (33), not --frames")
    parser.add_argument("--k-tx", default="4,6,8")
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--clips", default=(
        "hevc_b:BasketballDrive,BQTerrace,Cactus "
        "uvg:Beauty,Bosphorus,HoneyBee"
    ))
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--shard", default="0/1", help="i/N, clip-level")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--random", action="store_true",
                        help="Gate 0: random small trunk (never the 2B); needs --pn 0.06M")
    parser.add_argument("--model-type", default="infinity_layer12_po2")
    return parser.parse_args(argv)


def _parse_clips(spec: str):
    """``hevc_b:A,B uvg:C`` -> [(set, substring), ...] (substring matches the stem)."""
    wanted = []
    for group in spec.split():
        if ":" not in group:
            raise SystemExit(f"clip spec must be <set>:<name>[,<name>], got {group!r}")
        set_name, names = group.split(":", 1)
        for name in names.split(","):
            if name.strip():
                wanted.append((set_name.strip(), name.strip()))
    return wanted


def _resolve(spec, test_root):
    from wavear.diff.testset import collect

    wanted = _parse_clips(spec)
    by_set: dict[str, list] = {}
    for set_name, name in wanted:
        by_set.setdefault(set_name, []).append(name)
    out = []
    for set_name, names in by_set.items():
        clips = collect(test_root, (set_name,), max_clips=0)
        for name in names:
            hits = [c for c in clips if name.lower() in c.name.lower()]
            if len(hits) != 1:
                raise SystemExit(
                    f"{set_name}:{name} matched {len(hits)} clips: "
                    f"{[h.name for h in hits][:4]}"
                )
            out.append(hits[0])
    return out


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        print(f"[extract] gpu {args.gpu} -> {torch.cuda.get_device_name()}", flush=True)

    from wavear import tok_vae
    from wavear.eval import decode_stream, encode_stream, header_for, load_clip
    from wavear.infinity_trunk import (
        TemporalInfinity,
        load_infinity_checkpoint,
        load_new_parameters,
        load_vae,
        null_label,
        prepare_text,
    )
    from wavear.ip import IPPlan
    from wavear.mrtc import gop_plan
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.tok_metrics import Dists, Perceptual, recon_metrics

    register_169()
    model_args = json.loads(open(args.model_args).read())
    from wavear.grid import Grid, Scale

    # per-frame tokenizer schedule: the (t,h,w) ladder with t=1
    ladder = scales_for(args.pn, H_DIV_W_169)
    schedule = tuple((1, h, w) for (_, h, w) in ladder)
    height = schedule[-1][1] * 16
    width = schedule[-1][2] * 16
    k_txs = tuple(int(x) for x in args.k_tx.split(",") if x.strip())
    shard_index, shard_count = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_index < shard_count:
        raise SystemExit(f"bad --shard {args.shard}")
    clips = _resolve(args.clips, args.test_root)[shard_index::shard_count]
    print(f"[extract] shard {shard_index}/{shard_count}: {len(clips)} clips", flush=True)

    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(schedule)),
        frames=args.frames,
    )
    plan0 = IPPlan(
        frames=grid.frames,
        num_scales=grid.num_scales,
        k_tx=k_txs[0],
        i_period=args.i_period,
    )

    print(f"[extract] {len(clips)} clips x {len(k_txs)} k_tx, {grid.frames} frames, "
          f"{height}x{width}, {grid.num_scales} scales", flush=True)
    if args.random:
        if args.pn == "1M":
            raise SystemExit("--random is Gate 0 only; pass --pn 0.06M (never the 2B)")
        from wavear.infinity_trunk import build_random_infinity

        vae = load_vae(model_args["vae_path"], model_args.get("vae_type", 32))
        model = build_random_infinity(
            vae, model_type=args.model_type, pn=args.pn, batch_size=1
        )
        print(f"[extract] RANDOM trunk {args.model_type} pn={args.pn} (Gate 0)", flush=True)
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt is required unless --random")
        vae = load_vae(model_args["vae_path"], model_args.get("vae_type", 32))
        model = load_infinity_checkpoint(
            vae,
            model_args["model_path"],
            model_type=model_args.get("model_type", "infinity_2b"),
            pn=args.pn,
            bf16=bool(model_args.get("bf16", 1)),
        )
    temporal = TemporalInfinity(model, grid=grid, plan=plan0).to("cuda")
    if not args.random:
        report = load_new_parameters(temporal, args.ckpt)
        print(f"[extract] milestone {args.ckpt}: {report}", flush=True)
    text = prepare_text(model, null_label(model, 1))

    perceptual = Perceptual(device="cuda")
    dists = Dists(device="cuda")

    def metrics(gt, rec):
        return recon_metrics(gt, rec, perceptual=perceptual, dists=dists).as_dict()

    for clip in clips:
        clip_dir = Path(args.out) / clip.set_name / clip.name
        clip_dir.mkdir(parents=True, exist_ok=True)
        # Resume: only skip a clip when *every* requested k_tx is on disk.
        # Otherwise re-encode (0.5-1 min) so a run cut between k_tx values does
        # not lose the rest of that clip.
        all_done = all((clip_dir / f"k{k}" / "metrics.json").exists() for k in k_txs)
        if args.skip_existing and all_done:
            print(f"[extract] {clip.set_name}/{clip.name}: all k_tx cached, skip",
                  flush=True)
            continue
        started = time.time()
        gt_frames, load_meta = load_clip(
            clip.path,
            height=clip.source_height,
            width=clip.source_width,
            frames=args.frames,
            source_fps=clip.source_fps,
            fps=args.fps,
            out_height=height,
            out_width=width,
        )
        # load_clip returns (B,T,3,H,W); the VAE and the metrics both want BCTHW
        gt_frames = gt_frames.permute(0, 2, 1, 3, 4).contiguous().cuda()
        with torch.no_grad():
            codes_gt, _ = tok_vae.encode_clip(
                vae, gt_frames, schedule, temporal=False
            )
        torch.save(
            {"q": {c: q.cpu() for c, q in codes_gt.q_by_cell.items()},
             "scale_schedule": schedule},
            clip_dir / "codes_gt.pt",
        )
        with torch.no_grad():
            ceiling = tok_vae.decode(
                vae, tok_vae.sum_codes_from_cells(codes_gt), temporal=False
            )
        ceiling_metrics = metrics(gt_frames, ceiling)
        print(
            f"[extract] {clip.set_name}/{clip.name}: encoded in {time.time()-started:.1f}s, "
            f"ceiling LPIPS {ceiling_metrics['lpips']:.4f}", flush=True,
        )

        for k_tx in k_txs:
            run_dir = clip_dir / f"k{k_tx}"
            if args.skip_existing and (run_dir / "metrics.json").exists():
                print(f"[extract]   k{k_tx}: cached, skip", flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            plan = gop_plan(grid, k_tx, i_period=args.i_period)
            temporal.plan = IPPlan(
                frames=grid.frames,
                num_scales=grid.num_scales,
                k_tx=k_tx,
                i_period=args.i_period,
            )
            header = header_for(grid, plan, height, width, i_period=args.i_period)
            stream = encode_stream(codes_gt, plan, header)
            raw = stream.to_bytes()
            started = time.time()
            result = decode_stream(
                raw, model=model, vae=vae, text=text, grid=grid, temporal=temporal
            )
            elapsed = time.time() - started
            with torch.no_grad():
                zero = tok_vae.decode(
                    vae,
                    tok_vae.sum_codes_from_cells(codes_gt, k_tx=k_tx),
                    temporal=False,
                )
            rows = {
                "ar": metrics(gt_frames, result.recon),
                "zero": metrics(gt_frames, zero),
                "full": ceiling_metrics,
            }
            (run_dir / "stream.war2").write_bytes(raw)
            torch.save(result.recon.cpu(), run_dir / "recon.pt")
            torch.save(
                {"q": {c: q.cpu() for c, q in result.q_by_cell.items()},
                 "bits": {c: b.cpu() for c, b in result.bits_by_cell.items()}},
                run_dir / "cells.pt",
            )
            torch.save(
                {c: {k: v.cpu() for k, v in u.items()}
                 for c, u in result.uncertainty.items()},
                run_dir / "uncertainty.pt",
            )
            payload = {
                "tag": "diagnostic",
                "clip": clip.name,
                "set": clip.set_name,
                "k_tx": k_tx,
                "frames": grid.frames,
                "ar": rows["ar"],
                "zero_suffix": rows["zero"],
                "ceiling": rows["full"],
                "stats": result.stats,
                "decode_s": elapsed,
                "passes_per_frame": 1.0 + max(0, grid.num_scales - 1 - k_tx),
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            meta = {
                "ckpt": args.ckpt,
                "pn": args.pn,
                "k_tx": k_tx,
                "i_period": args.i_period,
                "height": height,
                "width": width,
                "frames": grid.frames,
                "num_scales": grid.num_scales,
                "d_bits": header.d_bits,
                "mask_id": header.mask_id,
                "vae_path": model_args["vae_path"],
                **load_meta,
                **result.stats,
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"[extract]   k{k_tx}: LPIPS {rows['ar']['lpips']:.4f} "
                f"(zero {rows['zero']['lpips']:.4f}, full {rows['full']['lpips']:.4f}) "
                f"bpp {result.stats['nominal_bpp']:.4f} in {elapsed:.0f}s",
                flush=True,
            )
    print("[extract] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
