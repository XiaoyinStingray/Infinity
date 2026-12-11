#!/usr/bin/env python3
"""R1b: what does one extra transmitted P-frame scale cost and buy?

The first R1 truncated **every** frame at ``k``, including the I anchor.  At low
``k_tx`` the I frame is ~94% of the budget, so that ladder answers "reallocate
bits from the I frame to the P frames", not "pay a bit more to transmit one more
P-frame scale".  Both are useful, but they are different questions.

This tool keeps the **I frame fully transmitted** and only truncates the P
frames, which is exactly the AR's operating structure:

```text
I frame   : all K scales  (constant, 10,936 tokens)
P frames  : scales 0..k-1 transmitted, the rest zero   (k = 1..K)
```

so ``bpp(k)`` reproduces the measured AR bpp at the same ``k`` (asserted), and
the curve answers:

* how many bpp does one more P-frame scale cost?
* does that scale beat the AR's generated suffix at the same k?

    python tools/diff_ar_r1_pframes.py --e1 .../e1_arprofile/r02 \
        --out .../e1_arprofile/r02/r1_pframes/r01/pframes.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)
DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"


def get_args(argv=None):
    p = argparse.ArgumentParser(description="R1b: I frame full, P frames truncated")
    p.add_argument("--e1", required=True)
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--k-tx", default="4,6,8")
    p.add_argument("--out", required=True)
    p.add_argument("--header-bytes", type=int, default=23)
    return p.parse_args(argv)


def interp(curve: dict[int, dict], bpp: float) -> float | None:
    pts = sorted((row["bpp"], row["lpips"]) for row in curve.values())
    if not pts:
        return None
    if bpp <= pts[0][0]:
        return pts[0][1]
    if bpp >= pts[-1][0]:
        return pts[-1][1]
    for (b0, l0), (b1, l1) in zip(pts, pts[1:]):
        if b0 <= bpp <= b1:
            w = 0.0 if b1 == b0 else (bpp - b0) / (b1 - b0)
            return l0 + w * (l1 - l0)
    return None


def main(argv=None) -> int:
    args = get_args(argv)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from wavear import tok_vae
    from wavear.data import decode_yuv_clip
    from wavear.diff.testset import list_clips
    from wavear.grid import Grid, Scale
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.token import scale_schedule
    from wavear.tok_metrics import Dists, Perceptual, recon_metrics

    k_txs = [int(x) for x in args.k_tx.split(",") if x.strip()]
    e1_root = Path(args.e1)
    runs = sorted(e1_root.glob("*/*/k*/metrics.json"))
    if not runs:
        raise SystemExit(f"no E1 runs under {e1_root}")

    register_169()
    ladder = scales_for("1M", H_DIV_W_169)
    K = len(ladder)
    grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=args.frames)
    sched = scale_schedule(grid)
    height, width = sched[-1][1] * 16, sched[-1][2] * 16
    tokens = [grid.cell_tokens(k) for k in range(K)]
    d_bits = 32
    header_bits = 8 * args.header_bytes
    pixels = height * width * args.frames

    vae, report = tok_vae.load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device)
    dists = Dists(device=args.device)

    by_clip: dict[tuple[str, str], dict[int, dict]] = {}
    for path in runs:
        meta = json.loads(path.read_text())
        by_clip.setdefault((meta["set"], meta["clip"]), {})[int(meta["k_tx"])] = meta

    rows = []
    for (set_name, clip_name), ar_by_k in sorted(by_clip.items()):
        specs = [c for c in list_clips(args.test_root, set_name) if c.name == clip_name]
        if len(specs) != 1:
            raise SystemExit(f"cannot resolve {set_name}/{clip_name}")
        clip = specs[0]
        raw = decode_yuv_clip(
            clip.path, args.frames,
            source_height=clip.source_height, source_width=clip.source_width,
            source_fps=clip.source_fps, fps=args.fps, height=height, width=width,
        )
        frames = (raw.unsqueeze(0).float().to(args.device) / 127.5 - 1.0)
        frames = frames.permute(0, 2, 1, 3, 4).contiguous()
        with torch.no_grad():
            codes, _ = tok_vae.encode_clip(vae, frames, sched, temporal=False)

        curve = {}
        for k in range(1, K + 1):
            sums = []
            for t in range(args.frames):
                kk = K if t == 0 else k  # I anchor stays fully transmitted
                q_list = [codes.q_by_cell[(j, t)] for j in range(K)]
                s = tok_vae.sum_codes([q_list], sched, k_tx=kk).squeeze(2)
                sums.append(s)
            lat = torch.stack(sums, dim=2)
            with torch.no_grad():
                rec = tok_vae.decode(vae, lat, temporal=False)
                m = recon_metrics(frames, rec, perceptual=perceptual, dists=dists)
            p_tokens = sum(tokens[:k]) * (args.frames - 1)
            bpp = ((sum(tokens) + p_tokens) * d_bits + header_bits) / pixels
            curve[k] = {"bpp": bpp, "lpips": m.lpips, "dists": m.dists,
                        "t_lpips": m.t_lpips}

        for k_tx, meta in sorted(ar_by_k.items()):
            bpp_ar = meta["stats"]["nominal_bpp"]
            err = abs(curve[k_tx]["bpp"] - bpp_ar) / max(bpp_ar, 1e-12)
            tr = interp(curve, bpp_ar)
            rows.append({
                "set": set_name, "clip": clip_name, "k_tx": k_tx,
                "bpp_ar": bpp_ar, "bpp_curve_at_k": curve[k_tx]["bpp"],
                "bpp_rel_err": err,
                "ar_lpips": meta["ar"]["lpips"],
                "trunc_same_k": curve[k_tx]["lpips"],
                "trunc_matched_bpp": tr,
                "delta_vs_ar": None if tr is None else tr - meta["ar"]["lpips"],
                "plus1": curve[min(k_tx + 1, K)]["lpips"],
                "plus1_bpp": curve[min(k_tx + 1, K)]["bpp"],
                "curve": curve,
            })
            print(f"[r1b] {set_name}/{clip_name[:20]} k{k_tx}: "
                  f"bpp {bpp_ar:.4f} (curve {curve[k_tx]['bpp']:.4f}, err {err:.1%}) "
                  f"AR {meta['ar']['lpips']:.4f} trunc_same_k {curve[k_tx]['lpips']:.4f} "
                  f"+1scale {curve[min(k_tx+1,K)]['lpips']:.4f} @ {curve[min(k_tx+1,K)]['bpp']:.4f}",
                  flush=True)

    summary = {}
    for k_tx in sorted({r["k_tx"] for r in rows}):
        sub = [r for r in rows if r["k_tx"] == k_tx]
        n = len(sub)
        summary[str(k_tx)] = {
            "clips": n,
            "bpp_ar": sum(r["bpp_ar"] for r in sub) / n,
            "bpp_curve_at_k": sum(r["bpp_curve_at_k"] for r in sub) / n,
            "bpp_rel_err_max": max(r["bpp_rel_err"] for r in sub),
            "ar_lpips": sum(r["ar_lpips"] for r in sub) / n,
            "trunc_same_k": sum(r["trunc_same_k"] for r in sub) / n,
            "plus1_lpips": sum(r["plus1"] for r in sub) / n,
            "plus1_bpp": sum(r["plus1_bpp"] for r in sub) / n,
            "delta_trunc_same_k_minus_ar": sum(r["trunc_same_k"] - r["ar_lpips"] for r in sub) / n,
            "delta_plus1_minus_ar": sum(r["plus1"] - r["ar_lpips"] for r in sub) / n,
            "ar_beats_same_k": sum(1 for r in sub if r["ar_lpips"] < r["trunc_same_k"]),
            "ar_beats_plus1": sum(1 for r in sub if r["ar_lpips"] < r["plus1"]),
        }
    payload = {"tag": "diagnostic", "e1": str(e1_root), "frames": args.frames,
               "rows": rows, "summary": summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
