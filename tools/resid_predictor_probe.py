"""P0-1: how well does "copy the previous frame's code" predict this frame?

Runs *before* any model exists, and decides whether r04 is worth a GPU week.
Two inputs, same math:

* ``--from-cells <eval dirs>``: reuse the ``cells.pt`` an eval already wrote
  (CPU only, no tokenizer, no GPU).  Only scales ``k < k_tx`` are exact there --
  for ``k >= k_tx`` the stored bits are *generated*, not GT -- which is exactly
  the region the rate argument lives in.
* ``--clips <yuv>`: encode with the frozen tokenizer, then measure every scale.

For each clip, each P frame ``t``, each scale ``k``:

```text
ref_s = q_{k,t-1}                 (native scale, exactly +-1/sqrt(d))
bits  = sign(q_{k,t})             (the BSQ bits the AR has to predict)
hit   = ref_s channel c == bit c  (bit for bit: the copy hypothesis)
m_t   = mean_c |corr_t[c]| / |q|  (coarse change; M2's confidence input)
```

``acc`` is the ceiling of "copy without a flag"; ``H(acc)`` is the rate a
*perfect* copy oracle would need -- and, unlike ``acc``, that is what decides
whether a P frame can approach 0 bytes:

    acc 0.85 -> 61% of nominal | 0.95 -> 29% | 0.99 -> 8% | 0.999 -> 1%

The numbers come from ``TemporalInfinity.cell_inputs`` (not a re-implementation)
so the resample convention, the code domain and the channel order are exactly
what the AR will see; a mismatch there is the one failure that looks like "the
reference is useless".

Usage:

    # zero GPU, using an eval that already ran:
    python tools/resid_predictor_probe.py \
      --from-cells $EXP/ar/v1_720p_r03/eval_ckpt250/HoneyBee_k8,... \
      --names HoneyBee,Beauty,Bosphorus --k-tx 8 \
      --out $EXP/ar/v1_720p_r04/p0_probe --dump $EXP/ar/v1_720p_r04/p0_probe/stats.pt

    # fresh clips (one GPU, ~10 min for three clips):
    python tools/resid_predictor_probe.py --model-args ... --tokenizer-ckpt ... \
      --clips "$HONEYBEE,$BEAUTY,$BOSPHORUS" --names ... --frames 17 --k-tx 8 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavear.grid import Grid, Scale  # noqa: E402
from wavear.infinity_trunk import TemporalInfinity  # noqa: E402
from wavear.ip import IPPlan  # noqa: E402
from wavear.layout import VideoLayout  # noqa: E402
from wavear.token import ClipCodes, scale_schedule  # noqa: E402


class ProbeModel(nn.Module):
    """The attribute surface ``cell_inputs`` needs, and nothing else.

    The probe must go through the *real* ``cell_inputs``; building a 2B to do
    that would cost a GPU and buy nothing (no weights are read).
    """

    def __init__(self, d_vae: int, depth: int = 1) -> None:
        super().__init__()
        self.C = d_vae
        self.num_heads = 2
        self.d_vae = d_vae
        self.norm0_ve = nn.Identity()
        self.word_embed = nn.Linear(d_vae, d_vae)
        self.lvl_embed = nn.Embedding(256, d_vae)
        self.unregistered_blocks = nn.ModuleList([nn.Identity() for _ in range(depth)])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}


def entropy(acc: float) -> float:
    if acc <= 0.0 or acc >= 1.0:
        return 0.0
    return -(
        acc * torch.log2(torch.tensor(acc)) + (1 - acc) * torch.log2(torch.tensor(1 - acc))
    ).item()


def grid_from_cells(cells: dict) -> Grid:
    frames = max(t for _, t in cells) + 1
    scales = max(k for k, _ in cells) + 1
    scales_out = []
    for k in range(scales):
        q = cells[(k, 0)]
        scales_out.append(Scale(k, int(q.shape[-2]), int(q.shape[-1])))
    return Grid(scales=tuple(scales_out), frames=frames)


def build_probe(grid: Grid, plan: IPPlan, d_vae: int, device: str) -> TemporalInfinity:
    return TemporalInfinity(
        ProbeModel(d_vae), grid=grid, plan=plan, adapter_layers=(0,),
        residual_input=True, resid_prior=True,
    ).eval().to(device)


def measure_clip(
    name: str,
    codes: ClipCodes,
    grid: Grid,
    plan: IPPlan,
    probe: TemporalInfinity,
    *,
    k_max: int,
    dump_per_scale: int,
    device: str,
) -> tuple[dict, dict]:
    """Per-scale acc / H(acc) / m_t through the real ``cell_inputs``."""
    frames = tuple(range(1, grid.frames))
    layout = VideoLayout.build(grid, plan, frames)
    dtype = next(iter(codes.q_by_cell.values())).dtype
    with torch.no_grad():
        inputs = probe.cell_inputs(codes, layout, 1, dtype, device)

    rows: dict[int, dict] = {}
    dumped: dict[int, list[torch.Tensor]] = {}
    for k in range(min(k_max, grid.num_scales)):
        hits, tokens = 0.0, 0
        ms: list[torch.Tensor] = []
        hs: list[torch.Tensor] = []
        for t in frames:
            cell = (k, t)
            item = inputs[cell]
            if item.ref_s is None:
                continue
            ref = item.ref_s.flatten(2).transpose(1, 2)  # (1, N, d)
            bits = codes.bits_by_cell[cell]
            eq = (ref > 0).float().eq(bits)
            hits += float(eq.float().sum())
            tokens += int(eq.numel())
            # k = 0 has no coarser layer: m_t = 0, so the gate is a constant
            # there (b is unidentifiable and stays 0 in the fit).
            if item.corr is None:
                m = torch.zeros(eq.shape[0] * eq.shape[1])
            else:
                m = item.corr.abs().mean(dim=1).flatten()
            ms.append(m.cpu())
            hs.append(eq.float().mean(-1).reshape(-1).cpu())
        if not tokens:
            continue
        acc = hits / tokens
        rows[k] = {"acc": acc, "H": entropy(acc), "tokens": tokens}
        m_flat, h_flat = torch.cat(ms), torch.cat(hs)
        n = min(m_flat.numel(), h_flat.numel())
        if n > dump_per_scale:
            step = max(1, n // dump_per_scale)
            m_flat, h_flat = m_flat[::step], h_flat[::step]
            n = min(m_flat.numel(), h_flat.numel())
        if n:
            rows[k]["m_mean"] = float(m_flat[:n].mean())
            dumped.setdefault(k, []).append(torch.stack([m_flat[:n], h_flat[:n]], dim=-1))
    print(
        f"[probe] {name}: "
        + ", ".join(
            f"k{k} acc={row['acc']:.4f} H={row['H']:.3f}" for k, row in sorted(rows.items())
        ),
        flush=True,
    )
    return rows, dumped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P0-1 copy-prior probe")
    parser.add_argument("--model-args", default=None)
    parser.add_argument("--tokenizer-ckpt", default=None)
    parser.add_argument("--tokenizer-sha256", default=None)
    parser.add_argument("--clips", default=None, help="comma-separated yuv paths")
    parser.add_argument("--split-file", default=None,
                        help="frozen progvc720 split json: calibrate on *val*, never on test")
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=16, help="clips to read from the split")
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--from-cells", default=None,
                        help="comma-separated eval dirs holding cells.pt (no GPU)")
    parser.add_argument("--names", default=None, help="comma-separated labels")
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--k-tx", type=int, default=8)
    parser.add_argument("--i-period", type=int, default=None)
    parser.add_argument("--source-height", type=int, default=1080)
    parser.add_argument("--source-width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--source-fps", type=float, default=None)
    parser.add_argument("--temporal-chunk", type=int, default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump", default=None, help="torch file with the (m_t, hit) samples")
    parser.add_argument("--dump-per-scale", type=int, default=200000)
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    report: dict[str, dict] = {}
    dumped_all: dict[int, list[torch.Tensor]] = {}
    meta: dict = {"k_tx": args.k_tx, "frames": args.frames}

    if args.from_cells:
        dirs = [d for d in args.from_cells.split(",") if d]
        names = [n for n in (args.names or "").split(",") if n] or [
            os.path.basename(d.rstrip("/")) for d in dirs
        ]
        if len(names) != len(dirs):
            raise SystemExit("--names must match --from-cells")
        device = "cpu"
        for name, directory in zip(names, dirs):
            cells = torch.load(os.path.join(directory, "cells.pt"), map_location="cpu")
            qmap = cells["q"] if isinstance(cells, dict) and "q" in cells else cells
            bmap = cells["bits"] if isinstance(cells, dict) and "bits" in cells else None
            if bmap is None:
                raise SystemExit(f"{directory}/cells.pt has no 'bits'")
            grid = grid_from_cells(qmap)
            plan = IPPlan(
                frames=grid.frames, num_scales=grid.num_scales, k_tx=args.k_tx,
                i_period=args.i_period if args.i_period is not None else grid.frames,
            )
            codes = ClipCodes(
                q_by_cell=qmap, bits_by_cell=bmap, scale_schedule=scale_schedule(grid)
            )
            d_vae = int(next(iter(codes.q_by_cell.values())).shape[1])
            probe = build_probe(grid, plan, d_vae, device)
            rows, dumped = measure_clip(
                name, codes, grid, plan, probe,
                k_max=args.k_tx, dump_per_scale=args.dump_per_scale, device=device,
            )
            report[name] = rows
            for k, chunks in dumped.items():
                dumped_all.setdefault(k, []).extend(chunks)
            meta.update({"frames": grid.frames, "num_scales": grid.num_scales, "d_bits": d_vae})
        print(
            "[probe] from-cells: only k < k_tx is exact (k >= k_tx bits are "
            "generated, not GT) -- that is the region the rate argument lives in."
        )
    else:
        if not (args.model_args and args.tokenizer_ckpt and (args.clips or args.split_file)):
            raise SystemExit(
                "need --from-cells, or --model-args + --tokenizer-ckpt + "
                "(--clips | --split-file)"
            )
        from wavear import tok_vae, vae_mem
        from wavear.eval import load_clip
        from wavear.resolution import H_DIV_W_169, register_169, scales_for
        from wavear.tokenizer import load_tokenizer

        register_169()
        # T=17 at 720p: the 3D VAE's group_norm allocates one full-resolution fp32
        # buffer (~7.5 GiB) and the final upsample another ~4 GiB.  eval.main
        # applies these exact patches; a probe that skipped them would OOM on a
        # 24 GiB card and look like "the probe is wrong".
        _gn = vae_mem.patch()
        _up = vae_mem.patch_upsample()
        if _gn or _up:
            print(f"[probe] chunked group_norm={_gn} upsample={_up}")
        vae_mem.patch_conv_inplace()
        model_args = json.loads(open(args.model_args).read())
        pn = model_args.get("pn", "1M")
        num_scales = len(scales_for(pn, H_DIV_W_169))
        tokenizer = load_tokenizer(
            model_args["vae_path"],
            vae_type=model_args.get("vae_type", 32),
            ckpt=args.tokenizer_ckpt,
            chunk=args.temporal_chunk,
            device="cuda",
            require_sha256=args.tokenizer_sha256,
            amp="bf16",
        )
        grid = tok_vae.grid_169(args.frames, num_scales=num_scales)
        plan = IPPlan(
            frames=grid.frames, num_scales=num_scales, k_tx=args.k_tx,
            i_period=args.i_period if args.i_period is not None else grid.frames,
        )
        schedule = tok_vae.schedule_169(num_scales)
        if args.split_file:
            # calibration must come from val (AGENTS 7.5 B): fitting the prior on
            # UVG and then reporting UVG is tuning on test.
            from wavear.data import decode_clip, frames_to_float, load_split

            split = load_split(args.split_file)
            clips = [str(c) for c in split[args.split_key]][: int(args.limit)]
            names = [n for n in (args.names or "").split(",") if n] or [
                os.path.basename(c) for c in clips
            ]
            loader = "split"
        else:
            clips = [c for c in args.clips.split(",") if c]
            names = [n for n in (args.names or "").split(",") if n] or [
                os.path.basename(c) for c in clips
            ]
            loader = "yuv"
        if len(names) != len(clips):
            raise SystemExit("--names must match the clip count")
        probe = None
        for name, clip in zip(names, clips):
            if loader == "split":
                ffmpeg = args.ffmpeg or "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"
                raw = decode_clip(
                    clip, args.frames, 0, ffmpeg=ffmpeg,
                    height=args.source_height, width=args.source_width,
                )
                frames = frames_to_float(raw, "cuda")
            else:
                frames, _meta = load_clip(
                    clip, height=args.source_height, width=args.source_width,
                    frames=args.frames, source_fps=args.source_fps or args.fps, fps=args.fps,
                    out_height=args.height, out_width=args.width,
                )
            with torch.no_grad():
                codes = tokenizer.encode(frames.cuda(), schedule)
            del frames
            torch.cuda.empty_cache()
            if probe is None:
                d_vae = int(next(iter(codes.q_by_cell.values())).shape[1])
                probe = build_probe(grid, plan, d_vae, "cuda")
            rows, dumped = measure_clip(
                name, codes, grid, plan, probe,
                k_max=num_scales, dump_per_scale=args.dump_per_scale, device="cuda",
            )
            report[name] = rows
            for k, chunks in dumped.items():
                dumped_all.setdefault(k, []).extend(chunks)
            meta.update({"frames": grid.frames, "num_scales": num_scales, "d_bits": d_vae})

    with open(os.path.join(args.out, "probe.json"), "w", encoding="utf-8") as handle:
        json.dump({**meta, "clips": list(report), "per_clip": report}, handle, indent=2)
    if args.dump:
        torch.save({k: torch.cat(v) for k, v in dumped_all.items()}, args.dump)
        print(f"[probe] dumped per-scale (m_t, hit) to {args.dump}")

    print(
        "\nverdict (PLAN_r04 §3.0): fine scales need acc >= 0.97 for the rate to "
        "collapse; 0.85 <= acc < 0.97 buys quality only; < 0.85 means the "
        "resample / code-domain convention is wrong -- stop and fix it."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
