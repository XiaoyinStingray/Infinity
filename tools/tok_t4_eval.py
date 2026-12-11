#!/usr/bin/env python3
"""T4 eval: G0 (bit-exact vs T3), G2 (200-val R-D), G3 (TF vs rollout), test sets.

Everything here is **bits-only**: the prefix is read from the stream, the suffix
comes from the frozen AR's argmax rollout, and the decoder never receives an
encoder tensor (AGENTS §7.5).  ``rate_bpp_ideal`` / ``nominal_bits`` /
``bitstream_bytes`` are reported separately; none of them is a coded bpp.

Modes
-----
``g0``    k_tx=13 stream decode vs the T3-20k package on the same clips.
          At the T4 init pin the two must agree **bit for bit** (no suffix).
``g2``    internal R-D: 200 val clips, T=8, k_tx grid, paired per clip.
``g3``    teacher-forced suffix vs argmax rollout suffix (training surrogate gap).
``test``  HEVC-B / UVG, reported separately (1080p -> 720p explicit resize).

Example
-------
    python tools/tok_t4_eval.py --mode g0 --vae ... --ckpt T4 --t3-ckpt T3 ...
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
DEFAULT_MODEL_ARGS = "/ghome/zhaojy/tasks/Infinity/wavear/pbs/model_args_2b.json"
DEFAULT_TEST_ROOT = "/gdata1/zhaojy/datasets/test"
SET_DIRS = {"HEVC-B": ("HEVC", "B"), "UVG": ("UVG",)}


def get_args(argv=None):
    p = argparse.ArgumentParser(description="T4 MRTC eval (bits-only)")
    p.add_argument("--mode", choices=("g0", "g2", "g3", "test"), required=True)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True, help="T4 (or T4-init) tokenizer package")
    p.add_argument("--t3-ckpt", default=None, help="T3-20k package (G0 reference)")
    p.add_argument("--model-args", default=DEFAULT_MODEL_ARGS)
    p.add_argument("--ar-ckpt", default=None,
                   help="AR v0 (r03) milestone; required for g2/g3/test")
    p.add_argument("--ar-random", action="store_true",
                   help="Gate-0: random trunk (decode equality only, NLL meaningless)")
    p.add_argument("--split", default=None, help="progvc720 split (g0/g2/g3)")
    p.add_argument("--clips", type=int, default=8, help="0 = all")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--k-tx", default="8", help="comma list, e.g. 4,6,8,10,13")
    p.add_argument("--i-period", type=int, default=33)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--sets", default="HEVC-B,UVG")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _load(argv, *, with_ar: bool = True):
    from wavear.tok_t4 import build_temporal
    from wavear.tokenizer import load_tokenizer
    from wavear.infinity_trunk import null_label, prepare_text

    tok = load_tokenizer(
        argv.vae,
        ckpt=argv.ckpt,
        chunk=argv.temporal_chunk,
        device=argv.device,
        amp="bf16",
    )
    tok.vae.eval()
    tok.vae.requires_grad_(False)
    temporal = text = None
    if with_ar:
        from wavear.tok_vae import grid_169

        temporal = build_temporal(
            tok.vae,
            argv.model_args,
            argv.ar_ckpt,
            grid=grid_169(argv.i_period),
            i_period=argv.i_period,
            checkpoint_blocks=False,
            per_frame=True,
            random_init=bool(getattr(argv, "ar_random", False)),
        )
        text = prepare_text(temporal.model, null_label(temporal.model, 1))
        temporal.model.eval()
    return tok, temporal, text


def _metrics(vae, temporal, text, frames, k_tx, *, i_period, perceptual, dists):
    from wavear.tok_t4 import eval_clip_rollout
    from wavear.tok_vae import grid_169

    grid = grid_169(frames.shape[2])
    return eval_clip_rollout(
        vae,
        temporal,
        text,
        frames,
        grid,
        k_tx=k_tx,
        i_period=i_period,
        perceptual=perceptual,
        dists=dists,
    )


def _load_val_clips(argv):
    from wavear.data import decode_clip, frames_to_float, load_split
    from wavear.tok_vae import to_bcthw

    if not argv.split:
        raise SystemExit("--split is required for g0/g2/g3")
    split = load_split(argv.split)
    paths = split["val"]
    if argv.clips:
        paths = paths[: argv.clips]
    out = []
    for path in paths:
        raw = decode_clip(path, argv.frames)
        out.append((path, to_bcthw(frames_to_float(raw, device=argv.device))))
    return out


def _summary(rows):
    from wavear.tok_metrics import mean_metrics

    summary = mean_metrics(rows)
    keys = ("tx_tokens", "i_tokens", "nominal_bits", "nominal_bpp", "rate_bpp_ideal",
            "bitstream_bytes", "header_bytes", "side_bytes")
    for key in keys:
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        if values:
            summary[key] = sum(values) / len(values)
    summary["clips"] = len(rows)
    return summary


# ----------------------------------------------------------------------
# G0: bit-exact against the T3 package
# ----------------------------------------------------------------------
def run_g0(argv) -> dict:
    from wavear.tok_metrics import Perceptual, try_dists
    from wavear.tok_t4 import eval_clip_rollout
    from wavear.tok_vae import (
        bits_to_q,
        decode_codes_gop,
        encode_clip_gop,
        grid_169,
        schedule_169,
        to_bcthw,
    )

    if not argv.t3_ckpt:
        raise SystemExit("g0 needs --t3-ckpt (the T4 init pin)")
    perceptual = Perceptual(device=argv.device)
    dists = try_dists(argv.device, chunk=2)
    tok_t4, temporal, text = _load(argv)
    from wavear.tokenizer import load_tokenizer

    tok_t3 = load_tokenizer(
        argv.vae,
        ckpt=argv.t3_ckpt,
        chunk=argv.temporal_chunk,
        device=argv.device,
        amp="bf16",
    )
    tok_t3.vae.eval()
    tok_t3.vae.requires_grad_(False)

    schedule = schedule_169()
    clips = _load_val_clips(argv)
    rows = []
    for path, frames in clips:
        codes4, _ = encode_clip_gop(
            tok_t4.vae, frames, schedule, temporal=True, i_period=argv.i_period
        )
        codes3, _ = encode_clip_gop(
            tok_t3.vae, frames, schedule, temporal=True, i_period=argv.i_period
        )
        flips = total = 0
        for cell, bits in codes4.bits_by_cell.items():
            ref = codes3.bits_by_cell[cell]
            flips += int((bits != ref).sum())
            total += int(bits.numel())
        recon3 = decode_codes_gop(
            tok_t3.vae,
            bits_to_q(codes3, tok_t3.vae),
            temporal=True,
            i_period=argv.i_period,
        )
        grid = grid_169(frames.shape[2])
        out4 = eval_clip_rollout(
            tok_t4.vae,
            temporal,
            text,
            frames,
            grid,
            k_tx=len(schedule),
            i_period=argv.i_period,
            perceptual=perceptual,
            dists=dists,
        )
        rows.append(
            {
                "clip": Path(path).name,
                "bit_flip_frac": flips / max(total, 1),
                "bits_compared": total,
                "max_abs_diff_vs_t3": float((out4["recon"] - recon3).abs().max()),
                "t4": {k: out4[k] for k in ("lpips", "dists", "psnr", "t_lpips")},
                "prefix_tokens": out4.get("tx_tokens"),
                "rate_bpp_ideal": out4.get("rate_bpp_ideal"),
            }
        )
    worst_diff = max(r["max_abs_diff_vs_t3"] for r in rows)
    worst_flip = max(r["bit_flip_frac"] for r in rows)
    summary = {
        "mode": "g0",
        "k_tx": int(len(schedule)),
        "clips": len(rows),
        "max_abs_diff_vs_t3": worst_diff,
        "max_bit_flip_frac": worst_flip,
        "bit_exact": worst_diff == 0.0 and worst_flip == 0.0,
        "t4": _summary([r["t4"] for r in rows]),
    }
    return {"summary": summary, "rows": rows}


# ----------------------------------------------------------------------
# G2: internal R-D on the frozen val split
# ----------------------------------------------------------------------
def run_g2(argv) -> dict:
    from wavear.tok_metrics import Perceptual, try_dists

    perceptual = Perceptual(device=argv.device)
    dists = try_dists(argv.device, chunk=2)
    tok, temporal, text = _load(argv)
    clips = _load_val_clips(argv)
    ks = [int(x) for x in argv.k_tx.split(",") if x]
    tables: dict[str, object] = {}
    for k_tx in ks:
        rows = []
        for path, frames in clips:
            row = _metrics(
                tok.vae,
                temporal,
                text,
                frames,
                k_tx,
                i_period=argv.i_period,
                perceptual=perceptual,
                dists=dists,
            )
            row["clip"] = Path(path).name
            rows.append(row)
        tables[str(k_tx)] = {"summary": _summary(rows), "rows": rows}
    return {
        "mode": "g2",
        "clips": len(clips),
        "frames": argv.frames,
        "k_tx": ks,
        "scope": "bits-only prefix + AR argmax suffix; tokenizer reconstruction, "
                 "not the coded bpp",
        "tables": tables,
    }


# ----------------------------------------------------------------------
# G3: teacher-forced suffix vs rollout suffix
# ----------------------------------------------------------------------
def run_g3(argv) -> dict:
    from wavear.tok_metrics import Perceptual, recon_metrics, try_dists
    from wavear.tok_t4 import rollout_clip, tf_clip
    from wavear.tok_vae import encode_clip_gop, grid_169, schedule_169

    perceptual = Perceptual(device=argv.device)
    dists = try_dists(argv.device, chunk=2)
    tok, temporal, text = _load(argv)
    clips = _load_val_clips(argv)
    ks = [int(x) for x in argv.k_tx.split(",") if x]
    schedule = schedule_169()
    rows = []
    for path, frames in clips:
        codes, _ = encode_clip_gop(
            tok.vae, frames, schedule, temporal=True, i_period=argv.i_period
        )
        grid = grid_169(frames.shape[2])
        for k_tx in ks:
            roll = rollout_clip(
                tok.vae,
                temporal,
                text,
                codes,
                grid,
                k_tx,
                i_period=argv.i_period,
                height=frames.shape[-2],
                width=frames.shape[-1],
            )
            tf = tf_clip(
                tok.vae, temporal, text, codes, grid, k_tx, i_period=argv.i_period
            )
            m_roll = recon_metrics(
                frames, roll["recon"], perceptual=perceptual, dists=dists
            ).as_dict()
            m_tf = recon_metrics(
                frames, tf["recon"], perceptual=perceptual, dists=dists
            ).as_dict()
            rows.append(
                {
                    "clip": Path(path).name,
                    "k_tx": k_tx,
                    "rollout": m_roll,
                    "teacher_forced": m_tf,
                    "delta_tf_minus_rollout": {
                        key: None
                        if m_tf[key] is None or m_roll[key] is None
                        else m_tf[key] - m_roll[key]
                        for key in ("lpips", "dists", "psnr", "t_lpips")
                    },
                }
            )
    summary = {}
    for k_tx in ks:
        part = [r for r in rows if r["k_tx"] == k_tx]
        summary[str(k_tx)] = {
            "clips": len(part),
            "dLPIPS": _mean([r["delta_tf_minus_rollout"]["lpips"] for r in part]),
            "dDISTS": _mean([r["delta_tf_minus_rollout"]["dists"] for r in part]),
            "dPSNR": _mean([r["delta_tf_minus_rollout"]["psnr"] for r in part]),
            "dt-LPIPS": _mean([r["delta_tf_minus_rollout"]["t_lpips"] for r in part]),
        }
    return {"mode": "g3", "frames": argv.frames, "summary": summary, "rows": rows}


def _mean(values):
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


# ----------------------------------------------------------------------
# test sets
# ----------------------------------------------------------------------
def run_test(argv) -> dict:
    from wavear.data import decode_yuv, frames_to_float, parse_yuv_name
    from wavear.tok_metrics import Perceptual, try_dists
    from wavear.tok_vae import to_bcthw

    perceptual = Perceptual(device=argv.device)
    dists = try_dists(argv.device, chunk=2)
    tok, temporal, text = _load(argv)
    ks = [int(x) for x in argv.k_tx.split(",") if x]
    root = Path(argv.test_root)
    payload: dict[str, object] = {
        "mode": "test",
        "ckpt": argv.ckpt,
        "frames": argv.frames,
        "resize": "1920x1080 -> 1280x720 (bicubic, ffmpeg)",
        "scope": "bits-only prefix + AR argmax suffix; not the coded bpp",
        "sets": {},
    }
    for name in [s.strip() for s in argv.sets.split(",") if s.strip()]:
        if name not in SET_DIRS:
            raise SystemExit(f"unknown set {name!r}; expected {tuple(SET_DIRS)}")
        files = sorted(root.joinpath(*SET_DIRS[name]).glob("*.yuv"))
        if not files:
            raise SystemExit(f"no .yuv under {root.joinpath(*SET_DIRS[name])}")
        per_k: dict[str, object] = {}
        for k_tx in ks:
            rows = []
            for path in files:
                info = parse_yuv_name(str(path))
                raw = decode_yuv(str(path), argv.frames, 0, **info)
                frames = to_bcthw(frames_to_float(raw, device=argv.device))
                row = _metrics(
                    tok.vae,
                    temporal,
                    text,
                    frames,
                    k_tx,
                    i_period=argv.i_period,
                    perceptual=perceptual,
                    dists=dists,
                )
                row["clip"] = path.name
                row["source"] = info
                rows.append(row)
            per_k[str(k_tx)] = {"summary": _summary(rows), "rows": rows}
        payload["sets"][name] = {
            "clips": len(files),
            "files": [p.name for p in files],
            "k_tx": per_k,
        }
    return payload


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.mode == "g0":
        payload = run_g0(args)
    elif args.mode == "g2":
        payload = run_g2(args)
    elif args.mode == "g3":
        payload = run_g3(args)
    else:
        payload = run_test(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    print(f"[tok_t4_eval] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
