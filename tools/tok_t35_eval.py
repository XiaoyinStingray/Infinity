#!/usr/bin/env python3
"""T3.5 gates: T=1 bit-identity, static drift, and paired val vs the T3 baseline.

Modes
-----
``t1``      frame 0 of the val clips: candidate vs baseline, both ``temporal=True``
            T=1.  Reports bit flips, q max, and decode LPIPS delta.  The gate is
            **bit-identical** (flip 0, max|Δpixel| 0).
``static``  duplicated frame-0 codes over T frames on UVG clips: drift to frame 0,
            flicker, copy floor.  Gate: ``to_frame0_mean < 0.01``.
``val``     paired T-frame decode from **bits** on the val split, each model with
            its own decoder; reports candidate - baseline deltas per metric.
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


def get_args(argv=None):
    p = argparse.ArgumentParser(description="T3.5 gates")
    p.add_argument("--mode", choices=("t1", "static", "val"), required=True)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True, help="candidate package")
    p.add_argument("--baseline-ckpt", required=True, help="T3-20k package")
    p.add_argument("--split", default=None, help="progvc720 split (t1/val)")
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--clips", default="HoneyBee,Bosphorus,Beauty")
    p.add_argument("--count", type=int, default=8, help="val clips (0 = all)")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _tokenizers(argv):
    from wavear.tokenizer import load_tokenizer

    cand = load_tokenizer(argv.vae, ckpt=argv.ckpt, chunk=argv.temporal_chunk,
                          device=argv.device, amp="bf16")
    base = load_tokenizer(argv.vae, ckpt=argv.baseline_ckpt, chunk=argv.temporal_chunk,
                          device=argv.device, amp="bf16")
    for tok in (cand, base):
        tok.vae.eval()
        tok.vae.requires_grad_(False)
    return cand, base


def _uvg_clip(path: str, frames: int, device):
    from wavear.data import decode_yuv, frames_to_float, parse_yuv_name
    from wavear.tok_vae import to_bcthw

    info = parse_yuv_name(path)
    raw = decode_yuv(path, frames, 0, **info)
    return to_bcthw(frames_to_float(raw, device=device))


def run_t1(argv) -> dict:
    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_metrics import Perceptual
    from wavear.tok_t35 import single_frame_rec
    from wavear.tok_vae import encode_clip, schedule_169, to_bcthw

    perceptual = Perceptual(device=argv.device)
    schedule = schedule_169()
    cand, base = _tokenizers(argv)
    split = load_split(argv.split)
    paths = split["val"] if argv.count == 0 else split["val"][: argv.count]
    rows = []
    for path in paths:
        raw = decode_clip(path, 1)
        frames = to_bcthw(frames_to_float(raw, device=argv.device))
        with torch.no_grad():
            codes_c, _ = encode_clip(cand.vae, frames, schedule, temporal=True, autocast_dtype=None)
            codes_b, _ = encode_clip(base.vae, frames, schedule, temporal=True, autocast_dtype=None)
            flips = total = 0
            qmax = 0.0
            for cell, bits in codes_c.bits_by_cell.items():
                ref = codes_b.bits_by_cell[cell]
                flips += int((bits != ref).sum())
                total += int(bits.numel())
                qmax = max(qmax, float((codes_c.q_by_cell[cell] - codes_b.q_by_cell[cell]).abs().max()))
            rec_c = single_frame_rec(cand.vae, codes_c, 0)
            rec_b = single_frame_rec(base.vae, codes_b, 0)
            rows.append(
                {
                    "clip": Path(path).name,
                    "bit_flip_frac": flips / max(total, 1),
                    "q_max": qmax,
                    "max_abs_pixel": float((rec_c - rec_b).abs().max()),
                    "lpips_cand": float(perceptual(rec_c, frames)),
                    "lpips_base": float(perceptual(rec_b, frames)),
                }
            )
    worst_flip = max(r["bit_flip_frac"] for r in rows)
    worst_pixel = max(r["max_abs_pixel"] for r in rows)
    return {
        "mode": "t1",
        "clips": len(rows),
        "max_bit_flip_frac": worst_flip,
        "max_abs_pixel": worst_pixel,
        "bit_identical": worst_flip == 0.0 and worst_pixel == 0.0,
        "rows": rows,
    }


def run_static(argv) -> dict:
    from wavear.tok_metrics import Perceptual
    from wavear.tok_t35 import static_gate
    from wavear.tok_vae import schedule_169

    perceptual = Perceptual(device=argv.device)
    schedule = schedule_169()
    cand, base = _tokenizers(argv)
    root = Path(argv.test_root) / "UVG"
    files = sorted(root.glob("*.yuv"))
    names = [c.strip() for c in argv.clips.split(",") if c.strip()]
    rows = []
    for name in names:
        hits = [f for f in files if f.name.lower().startswith(name.lower())]
        if not hits:
            raise SystemExit(f"no UVG clip {name!r}")
        frames = _uvg_clip(str(hits[0]), argv.frames, argv.device)
        with torch.no_grad():
            row = {
                "clip": hits[0].name,
                "candidate": static_gate(cand.vae, frames, schedule, perceptual=perceptual),
                "baseline": static_gate(base.vae, frames, schedule, perceptual=perceptual),
            }
        rows.append(row)
    summary = {
        "mode": "static",
        "clips": len(rows),
        "to_frame0_mean": sum(r["candidate"]["to_frame0_mean"] for r in rows) / len(rows),
        "to_prev_mean": sum(r["candidate"]["to_prev_mean"] for r in rows) / len(rows),
        "copy_psnr": sum(r["candidate"]["copy_psnr"] for r in rows) / len(rows),
        "baseline_to_frame0_mean": sum(r["baseline"]["to_frame0_mean"] for r in rows) / len(rows),
        "pass": all(r["candidate"]["to_frame0_mean"] < 0.01 for r in rows),
    }
    return {"summary": summary, "rows": rows}


def run_val(argv) -> dict:
    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_metrics import Perceptual, recon_metrics
    from wavear.tok_vae import (
        bits_to_q,
        decode_codes_gop,
        encode_clip_gop,
        schedule_169,
        to_bcthw,
    )

    perceptual = Perceptual(device=argv.device)
    schedule = schedule_169()
    cand, base = _tokenizers(argv)
    split = load_split(argv.split)
    paths = split["val"] if argv.count == 0 else split["val"][: argv.count]
    rows = []
    for path in paths:
        raw = decode_clip(path, argv.frames)
        frames = to_bcthw(frames_to_float(raw, device=argv.device))
        row = {"clip": Path(path).name}
        for tag, tok in (("cand", cand), ("base", base)):
            with torch.no_grad():
                codes, _ = encode_clip_gop(
                    tok.vae, frames, schedule, temporal=True, i_period=argv.frames
                )
                rec = decode_codes_gop(
                    tok.vae, bits_to_q(codes, tok.vae), temporal=True, i_period=argv.frames
                )
                row[tag] = recon_metrics(
                    frames, rec, perceptual=perceptual
                ).as_dict()
        row["delta"] = {
            key: (row["cand"][key] - row["base"][key])
            for key in ("lpips", "psnr", "t_lpips")
            if row["cand"].get(key) is not None and row["base"].get(key) is not None
        }
        rows.append(row)
    summary = {
        "mode": "val",
        "clips": len(rows),
        "frames": argv.frames,
        "dLPIPS": sum(r["delta"].get("lpips", 0.0) for r in rows) / len(rows),
        "dt-LPIPS": sum(r["delta"].get("t_lpips", 0.0) for r in rows) / len(rows),
        "dPSNR": sum(r["delta"].get("psnr", 0.0) for r in rows) / len(rows),
        "lpips_cand": sum(r["cand"]["lpips"] for r in rows) / len(rows),
        "lpips_base": sum(r["base"]["lpips"] for r in rows) / len(rows),
    }
    return {"summary": summary, "rows": rows}


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    payload = {"t1": run_t1, "static": run_static, "val": run_val}[args.mode](args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    head = payload.get("summary", payload)
    print(json.dumps({k: v for k, v in head.items() if k != "rows"}, indent=2))
    print(f"[t35-eval] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
