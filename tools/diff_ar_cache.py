#!/usr/bin/env python3
"""E2 on-policy cache: AR decode of the **training** split, 4-way shardable.

E2 needs the AR's *decoded* (argmax-fed-back) output on progvc720 **train**
clips -- the 6 test clips in `e1_arprofile` are for measurement only.  This tool
produces that cache once; every E2 arm (A1-A8) reuses it.

What is stored per (clip, k_tx), per frame:

```text
q_ar   dict[(k,t)] -> (1,32,h_k,w_k)  fp32, the decoded codes (transmitted + argmax)
q_gt   dict[(k,t)] -> same            GT codes of the **suffix** cells (training target)
unc    dict[(k,t)] -> entropy/margin/p_argmax per token, suffix cells only
meta.json                            ckpt / k_tx / frames / start / clip / commit
```

No `recon.pt` and no metrics: the cache is for training, not for eval (the
perceptual loss decodes on the fly).  A shard is clip-level, so every
(clip, k_tx) stays complete.

Sharding without `CUDA_VISIBLE_DEVICES` (AGENTS §5): `--gpu i` calls
`torch.cuda.set_device(i)` before anything else, so every hard-coded `"cuda"`
in the stack resolves to GPU `i`.

    python tools/diff_ar_cache.py --ckpt .../ckpt_step1000.pth \
        --clips 200 --frames 17 --k-tx 4,6,8 --shard 0/4 --gpu 0 \
        --out /gdata1/.../diffusion/e2_cache/r02_k8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

DEFAULT_SPLIT = "/gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json"
DEFAULT_FFMPEG = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"


def get_args(argv=None):
    p = argparse.ArgumentParser(description="E2 on-policy cache")
    p.add_argument("--model-args", default="wavear/pbs/model_args_2b.json")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pn", default="1M")
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--split-key", default="train")
    p.add_argument("--clips", type=int, default=200, help="clips from the split head")
    p.add_argument("--start-offset", type=int, default=-1,
                   help="-1 = random start per clip within the source")
    p.add_argument("--clip-frames", type=int, default=81,
                   help="frames in a progvc720 source clip")
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--i-period", type=int, default=33)
    p.add_argument("--k-tx", default="4,6,8")
    p.add_argument("--shard", default="0/1", help="i/N, clip-level")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        print(f"[cache] gpu {args.gpu} -> {torch.cuda.get_device_name()}", flush=True)

    from wavear import tok_vae
    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.eval import decode_stream, encode_stream, header_for
    from wavear.grid import Grid, Scale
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
    from wavear.token import scale_schedule

    register_169()
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit(f"bad --shard {args.shard}")

    split = load_split(args.split)
    clips = list(split[args.split_key])[: args.clips]
    n_total = len(clips)
    clips = clips[index::count]
    print(f"[cache] shard {index}/{count}: {len(clips)}/{n_total} clips", flush=True)

    model_args = json.loads(open(args.model_args).read())
    ladder = scales_for(args.pn, H_DIV_W_169)
    grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=args.frames)
    sched = scale_schedule(grid)
    height, width = sched[-1][1] * 16, sched[-1][2] * 16
    k_txs = tuple(int(x) for x in args.k_tx.split(",") if x.strip())

    vae = load_vae(model_args["vae_path"], model_args.get("vae_type", 32))
    model = load_infinity_checkpoint(
        vae, model_args["model_path"],
        model_type=model_args.get("model_type", "infinity_2b"),
        pn=args.pn, bf16=bool(model_args.get("bf16", 1)),
    )
    plan0 = IPPlan(frames=grid.frames, num_scales=grid.num_scales,
                   k_tx=k_txs[0], i_period=args.i_period)
    temporal = TemporalInfinity(model, grid=grid, plan=plan0).to("cuda")
    print(f"[cache] ckpt: {load_new_parameters(temporal, args.ckpt)}", flush=True)
    text = prepare_text(model, null_label(model, 1))

    rng = random.Random(args.seed + index)
    out_root = Path(args.out)
    started = time.time()
    for i, clip_path in enumerate(clips):
        stem = Path(clip_path).stem
        all_done = all((out_root / stem / f"k{k}" / "meta.json").exists() for k in k_txs)
        if args.skip_existing and all_done:
            print(f"[cache] {i+1}/{len(clips)} {stem}: cached", flush=True)
            continue
        start = args.start_offset
        if start < 0:
            start = rng.randrange(0, max(1, args.clip_frames - args.frames))
        raw = decode_clip(clip_path, args.frames, start, ffmpeg=args.ffmpeg,
                          height=height, width=width)
        gt = frames_to_float(raw, "cuda")                    # (1,T,3,H,W)
        gt = gt.permute(0, 2, 1, 3, 4).contiguous()          # (1,3,T,H,W)
        with torch.no_grad():
            codes_gt, _ = tok_vae.encode_clip(vae, gt, sched, temporal=False)

        for k_tx in k_txs:
            run_dir = out_root / stem / f"k{k_tx}"
            if args.skip_existing and (run_dir / "meta.json").exists():
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            plan = gop_plan(grid, k_tx, i_period=args.i_period)
            temporal.plan = IPPlan(frames=grid.frames, num_scales=grid.num_scales,
                                   k_tx=k_tx, i_period=args.i_period)
            header = header_for(grid, plan, height, width, i_period=args.i_period)
            stream = encode_stream(codes_gt, plan, header)
            raw_bytes = stream.to_bytes()
            t0 = time.time()
            res = decode_stream(raw_bytes, model=model, vae=vae, text=text,
                                grid=grid, temporal=temporal)
            # only the suffix cells are a training target; transmitted cells are
            # identical in AR and GT by construction
            q_gt_suffix = {
                (k, t): codes_gt.q_by_cell[(k, t)].to(torch.float16).cpu()
                for t in range(grid.frames)
                for k in range(k_tx, grid.num_scales)
            }
            torch.save(
                {"q_ar": {c: q.to(torch.float16).cpu() for c, q in res.q_by_cell.items()},
                 "bits_ar": {c: b.cpu() for c, b in res.bits_by_cell.items()},
                 "q_gt_suffix": q_gt_suffix},
                run_dir / "codes.pt",
            )
            torch.save({c: {k: v.cpu() for k, v in u.items()}
                        for c, u in res.uncertainty.items()}, run_dir / "unc.pt")
            meta = {
                "clip": clip_path, "stem": stem, "start": start,
                "frames": grid.frames, "k_tx": k_tx, "i_period": args.i_period,
                "height": height, "width": width, "num_scales": grid.num_scales,
                "ckpt": args.ckpt, **res.stats,
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[cache] {i+1}/{len(clips)} {stem} k{k_tx}: "
                  f"{time.time()-t0:.0f}s, bpp {res.stats['nominal_bpp']:.4f}", flush=True)
    print(f"[cache] done shard {index}/{count} in {(time.time()-started)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
