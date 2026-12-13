"""P0-1: how well does "copy the previous frame's code" predict this frame?

Runs *before* any model code exists, and decides whether r04 is worth a GPU
week.  It reads only the frozen tokenizer, so it needs no 2B and no checkpoint:

```text
for each clip, each P frame t, each scale k:
    ref_s = q_{k,t-1}                 (native scale, exactly +-1/sqrt(d))
    bits  = sign(q_{k,t})             (the BSQ bits the AR has to predict)
    hit   = ref_s channel c == bit c  (bit for bit: the copy hypothesis)
    m_t   = mean_c |corr_t[c]| / |q|  (coarse change; M2's confidence input)
```

``acc`` is the ceiling of "copy without a flag".  ``H(acc)`` is the rate that a
*perfect* copy oracle would need -- and, unlike ``acc``, that is what decides
whether a P frame can approach 0 bytes:

    acc 0.85 -> 61% of nominal | 0.95 -> 29% | 0.99 -> 8% | 0.999 -> 1%

The numbers are produced through ``TemporalInfinity.cell_inputs`` (not a
re-implementation) so the resample convention, the code domain and the channel
order are exactly what the AR will see; a mismatch there is the one failure that
looks like "the reference is useless".

Usage (one GPU, ~10 min for three clips):

    python tools/resid_predictor_probe.py \
        --model-args $ARGS --tokenizer-ckpt $T3 --tokenizer-sha256 $SHA \
        --clips "$HONEYBEE,$BEAUTY,$BOSPHORUS" \
        --frames 17 --k-tx 8 --out exp/ar/v1_720p_r04/p0_probe \
        --dump exp/ar/v1_720p_r04/p0_probe/stats.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavear.infinity_trunk import TemporalInfinity  # noqa: E402
from wavear.ip import IPPlan  # noqa: E402
from wavear.layout import VideoLayout  # noqa: E402
from wavear import tok_vae  # noqa: E402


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
        self.lvl_embed = nn.Embedding(128, d_vae)
        self.unregistered_blocks = nn.ModuleList([nn.Identity() for _ in range(depth)])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}


def entropy(acc: float) -> float:
    if acc <= 0.0 or acc >= 1.0:
        return 0.0
    return -(acc * torch.log2(torch.tensor(acc)) + (1 - acc) * torch.log2(torch.tensor(1 - acc))).item()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P0-1 copy-prior probe")
    parser.add_argument("--model-args", required=True)
    parser.add_argument("--tokenizer-ckpt", required=True)
    parser.add_argument("--tokenizer-sha256", default=None)
    parser.add_argument("--clips", required=True, help="comma-separated yuv paths")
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

    from wavear.eval import load_clip
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.tokenizer import load_tokenizer

    register_169()
    # T=17 at 720p: the 3D VAE's group_norm allocates one full-resolution fp32
    # buffer (~7.5 GiB) and the final upsample another ~4 GiB.  eval.main applies
    # these exact patches; a probe that skipped them would OOM on a 24 GiB card
    # and look like "the probe is wrong".
    from wavear import vae_mem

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
    probe = None

    clips = [c for c in args.clips.split(",") if c]
    names = [n for n in (args.names or "").split(",") if n] or [
        os.path.basename(c) for c in clips
    ]
    os.makedirs(args.out, exist_ok=True)
    report: dict[str, dict] = {}
    dumped: dict[int, list[torch.Tensor]] = {}
    layout = VideoLayout.build(grid, plan, tuple(range(1, grid.frames)))

    for name, clip in zip(names, clips):
        frames, _meta = load_clip(
            clip, height=args.source_height, width=args.source_width,
            frames=args.frames, source_fps=args.source_fps or args.fps, fps=args.fps,
            out_height=args.height, out_width=args.width,
        )
        with torch.no_grad():
            codes = tokenizer.encode(frames.cuda(), schedule)
        if probe is None:
            # d_bits is a property of the *codes*, not of the config: read it off
            d_vae = int(next(iter(codes.q_by_cell.values())).shape[1])
            probe = TemporalInfinity(
                ProbeModel(d_vae), grid=grid, plan=plan, adapter_layers=(0,),
                residual_input=True, resid_prior=True,
            ).eval()
        del frames
        torch.cuda.empty_cache()
        with torch.no_grad():
            inputs = probe.cell_inputs(
                codes, layout, 1, codes.q_by_cell[(0, 1)].dtype, "cuda"
            )
        rows: dict[int, dict] = {}
        for k in range(num_scales):
            hits, tokens = 0.0, 0
            ms: list[torch.Tensor] = []
            hs: list[torch.Tensor] = []
            for t in range(1, grid.frames):
                cell = (k, t)
                item = inputs[cell]
                if item.ref_s is None:
                    continue
                ref = item.ref_s.flatten(2).transpose(1, 2)   # (1, N, d)
                bits = codes.bits_by_cell[cell]
                eq = (ref > 0).float().eq(bits)
                hits += float(eq.float().sum())
                tokens += int(eq.numel())
                # k = 0 has no coarser layer: m_t = 0, so the gate is a constant
                # there (b is unidentifiable and stays 0 in the fit).
                if item.corr is None:
                    m = torch.zeros(eq.shape[:2])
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
            if n > args.dump_per_scale:
                step = max(1, n // args.dump_per_scale)
                m_flat, h_flat = m_flat[::step], h_flat[::step]
                n = min(m_flat.numel(), h_flat.numel())
            rows[k]["m_mean"] = float(m_flat[:n].mean()) if n else 0.0
            dumped.setdefault(k, []).append(torch.stack([m_flat[:n], h_flat[:n]], dim=-1))
        report[name] = rows
        print(f"[probe] {name}: " + ", ".join(
            f"k{k} acc={row['acc']:.4f} H={row['H']:.3f}" for k, row in sorted(rows.items())
        ), flush=True)

    with open(os.path.join(args.out, "probe.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "clips": names,
                "frames": grid.frames,
                "k_tx": args.k_tx,
                "num_scales": num_scales,
                "d_bits": d_vae,
                "per_clip": report,
            },
            handle,
            indent=2,
        )
    if args.dump:
        torch.save({k: torch.cat(v) for k, v in dumped.items()}, args.dump)
        print(f"[probe] dumped per-scale (m_t, hit) to {args.dump}")

    print(
        "\nverdict (PLAN_r04 §3.0): fine scales k>=8 need acc >= 0.97 for the rate "
        "to collapse; 0.85 <= acc < 0.97 buys quality only; < 0.85 means the "
        "resample / code-domain convention is wrong -- stop and fix it."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
