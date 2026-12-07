"""G121 self-check ladder: run these steps in order, do not skip.

This is **interactive only** (AGENTS §7.1: do not qsub a 1-step smoke).  Each
step prints one line and stops on the first failure, so a broken assumption is
not buried under a training log.  Log the output into ``exp/<run_id>/``.

```bash
# works on the laptop: schedule math only, no CUDA, no weights
python -m wavear.g121_check --dry-run

# on G121 (3090, sm86): needs the repo's Infinity loader + weights
python -m wavear.g121_check --step selfcheck --pn 0.25M --frames 3
python -m wavear.g121_check --step iframe    --pn 0.25M
```

Steps:

```text
register   16:9 ladder in dynamic_resolution_h_w, print the schedule
selfcheck  build Infinity, assert norm0_ve / cond_drop_rate / flex, rope key
iframe     one I frame: assembled input vs the stock three lines, then logits
```

Start at ``--pn 0.25M``: a 3090 has 24 G and 720p with a 2B trunk is likely to
OOM.  Only after 0.25M is clean should 720p go to a small A800 PBS run (with a
reason, per §7.1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def _schedule(pn: str) -> None:
    from .resolution import H_DIV_W_169, is_registered, register_169, scales_for

    register_169()
    schedule = scales_for(pn, H_DIV_W_169)
    tokens = sum(h * w for _, h, w in schedule)
    print(f"[register] h_div_w={H_DIV_W_169} pn={pn} registered={is_registered()}")
    print(f"[register] scales={len(schedule)} finest={schedule[-1]} tokens/frame={tokens}")
    print(f"[register] schedule={schedule}")


def _plan(pn: str, frames: int, gop: int, k_tx: int):
    from .ip import IPPlan
    from .resolution import scales_for
    from .grid import Grid, Scale

    schedule = scales_for(pn)
    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(schedule)),
        frames=frames,
    )
    plan = IPPlan(frames=frames, num_scales=grid.num_scales, k_tx=k_tx, i_period=gop)
    return grid, plan


def _load(args):
    """Load VAE + trunk ourselves.

    ``tools.run_infinity`` imports ``cv2`` at module scope and the cluster image
    has no libGL, so importing it fails before any weight is touched.
    """
    from .infinity_trunk import load_infinity_checkpoint, load_vae

    model_args = json.loads(open(args.model_args_file).read())
    vae = load_vae(
        model_args["vae_path"],
        model_args.get("vae_type", 32),
        model_args.get("apply_spatial_patchify", 0),
    )
    model = load_infinity_checkpoint(
        vae,
        model_args["model_path"],
        model_type=model_args.get("model_type", "infinity_2b"),
        pn=model_args.get("pn", args.pn),
        bf16=bool(model_args.get("bf16", 1)),
    )
    return model, vae, None, None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", default="register",
                        choices=["register", "selfcheck", "iframe", "longclip", "acc"])
    parser.add_argument("--random", action="store_true", help="random small trunk")
    parser.add_argument("--model-type", default="infinity_layer12_po2")
    parser.add_argument("--split-file", default="/gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json")
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    parser.add_argument("--clip-frames", type=int, default=81)
    parser.add_argument("--pn", default="0.25M")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--gop", type=int, default=None)
    parser.add_argument("--k_tx", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--t5", default=None)
    parser.add_argument("--model-args-file", default=None, help="JSON: vae_path/model_path/...")
    parser.add_argument("--dry-run", action="store_true", help="schedule math only")
    args = parser.parse_args(argv)

    _schedule(args.pn)
    grid, plan = _plan(args.pn, args.frames, args.gop or args.frames, args.k_tx)
    print(f"[plan] frames={plan.frames} scales={plan.num_scales} k_tx={plan.k_tx} "
          f"i_frames={plan.i_frames()} etime_rows={plan.etime_size}")
    if args.dry_run or args.step == "register":
        return 0

    from .grid import Grid, Scale
    from .infinity_trunk import TemporalInfinity
    from .ip import IPPlan
    from .layout import VideoLayout
    from .resolution import scales_for

    if args.random:
        from .infinity_trunk import build_random_infinity, load_vae

        model_args = json.loads(open(args.model_args_file).read())
        vae = load_vae(
            model_args["vae_path"],
            model_args.get("vae_type", 32),
            model_args.get("apply_spatial_patchify", 0),
        )
        model = build_random_infinity(vae, model_type=args.model_type, pn=args.pn)
    else:
        model, vae, _, _ = _load(args)
    temporal = TemporalInfinity(model, grid=grid, plan=plan).to("cuda")
    info = temporal.self_check()
    for key, value in info.items():
        print(f"[selfcheck] {key} = {value}")
    if args.step == "selfcheck":
        return 0

    if args.step == "acc":
        # Is the (correctly loaded) frozen 2B actually good on this data?
        # Runs one real I frame and reports per-scale bit accuracy.  A random
        # block stack gives 50% here, which is how the key-mismatch bug showed.
        from .data import ClipSampler, decode_clip, frames_to_float, load_split
        from .infinity_trunk import null_label, prepare_text
        from .layout import VideoLayout
        from .token import ClipCodes, encode_clip, scale_schedule as sched_fn

        split = load_split(args.split_file)
        split.setdefault("clip_frames", args.clip_frames)
        sampler = ClipSampler(split, "train", frames=args.frames, seed=0)
        clip, start = sampler.sample()
        # frames must be pixel-aligned with the schedule (finest cell * 16),
        # exactly like train.py does; 720p input against a 0.25M schedule
        # silently produces 1M features and the encoder then mismatches
        last = sched_fn(grid)[-1]
        frames_u8 = decode_clip(
            clip, args.frames, start, ffmpeg=args.ffmpeg,
            height=last[1] * 16, width=last[2] * 16,
        )
        with torch.no_grad():
            raws = []
            for t in range(frames_u8.shape[0]):
                raw = vae.encode_for_raw_features(
                    frames_to_float(frames_u8, "cuda")[:, t], scale_schedule=sched_fn(grid)
                )[0]
                raws.append(raw.squeeze(2) if raw.dim() == 5 else raw)
            codes = encode_clip(vae.quantizer, torch.stack(raws, dim=1), sched_fn(grid))
        label = null_label(model, 1)
        text = prepare_text(model, label)
        logits, _, layout = temporal.forward_window(codes, text, frames=(0,), per_frame=False)
        print(f"[acc] clip={os.path.basename(clip)} start={start} tokens={layout.num_tokens}")
        for k in range(grid.num_scales):
            sl = layout.token_slice((k, 0))
            lg = logits[:, sl].reshape(1, -1, 32, 2)
            bt = codes.bits_by_cell[(k, 0)].reshape(1, -1, 32)
            acc = (lg.argmax(-1) == bt.long()).float().mean().item()
            print(f"[acc] scale {k:2d}  N={sl.stop - sl.start:5d}  bit_acc={acc:.3f}")
        return 0

    if args.step == "longclip":
        # P0 guard: 129-frame single GOP -> refs at dt=128 must not crash
        from .slots import ref_slots
        from .token import ClipCodes, scale_schedule

        grid129 = Grid(
            scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(scales_for(args.pn))),
            frames=args.frames,
        )
        plan129 = IPPlan(frames=args.frames, num_scales=grid129.num_scales, k_tx=args.k_tx)
        codes = ClipCodes(
            q_by_cell={
                (k, t): torch.zeros(1, model.d_vae, grid129.scale(k).height, grid129.scale(k).width)
                for t in range(args.frames)
                for k in range(grid129.num_scales)
            },
            bits_by_cell={
                (k, t): torch.zeros(1, grid129.cell_tokens(k), 32)
                for t in range(args.frames)
                for k in range(grid129.num_scales)
            },
            scale_schedule=scale_schedule(grid129),
        )
        long_clip = TemporalInfinity(model, grid=grid129, plan=plan129).to("cuda")
        frames = plan129.window_at(plan129.max_start(2), 2)
        layout = VideoLayout.build(grid129, plan129, frames)
        inputs = long_clip.cell_inputs(codes, layout, 1, torch.float32, "cuda")
        last = frames[-1]
        max_dt = max(
            slot.dt
            for k in range(grid129.num_scales)
            for slot in ref_slots(grid129, plan129, (k, last), geometry="ben")
        )
        print(f"[longclip] frames={args.frames} window={frames} max_ref_dt={max_dt} "
              f"adapter_max_dt={long_clip.adapters['{}'.format(long_clip.adapter_layers[0])].max_dt}")
        assert inputs[(0, last)].short is not None
        print("[longclip] PASS: 129-frame refs built without dt overflow")
        return 0

    from .infinity_trunk import null_label, prepare_text
    from .token import encode_frame, scale_schedule

    label = null_label(model, args.batch)
    text = prepare_text(model, label)
    schedule = scale_schedule(grid)
    # deterministic toy features: the shape/dtype path matters, not the content
    # deterministic garbage features: only the shape/dtype path matters here
    raw = torch.randn(
        args.batch, model.d_vae, grid.scales[-1].height, grid.scales[-1].width, device="cuda"
    )
    q_list, bits_list = encode_frame(vae.quantizer, raw, schedule)
    from .token import ClipCodes

    codes = ClipCodes(
        q_by_cell={(k, 0): q for k, q in enumerate(q_list)},
        bits_by_cell={(k, 0): b for k, b in enumerate(bits_list)},
        scale_schedule=schedule,
    )
    report = temporal.compare_i_frame_with_stock(codes, text, label)
    for key, value in report.items():
        print(f"[iframe] {key} = {value}")
    # Tolerances, not exact zero: the stock path embeds the whole concatenated
    # code-sum in one word_embed call while we embed per cell, so float32
    # accumulation order differs by ~1e-7; bf16 blocks then give ~1e-3 relative
    # logit noise.  Anything above that is a real wiring bug.
    input_ok = report["input_max_abs"] <= 1e-5
    rel = report["logit_max_abs"] / max(report["logit_scale"], 1e-9)
    logit_ok = rel <= 1e-2
    print(f"[iframe] relative logit diff = {rel:.3e} (tolerance 1e-2)")
    if not input_ok:
        print("[iframe] FAIL: assembled input differs from the stock path", file=sys.stderr)
        return 2
    if not logit_ok:
        print("[iframe] FAIL: logits differ beyond bf16 noise", file=sys.stderr)
        return 3
    print("[iframe] PASS: input matches (~1e-7) and logits match within bf16 noise")
    print(
        f"[iframe] gpu peak allocated = {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
        f"reserved = {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
