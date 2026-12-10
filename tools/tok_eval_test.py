#!/usr/bin/env python3
"""Formal tokenizer eval on HEVC-B and UVG, reported **separately**.

* Source: raw ``yuv420p`` 1920x1080 (HEVC-B / UVG); the codec contract is
  1280x720, so each clip is explicitly resized and the report records it.
* T=8 window from the start, bits-only paired 2D (frozen VAE) vs 3D checkpoint.
* ``t-LPIPS`` is computed on adjacent decoded frames at the **source fps**
  (UVG is 120 fps vs 16 fps training: domain gap, report as auxiliary).
* This is a tokenizer reconstruction eval; the full codec bpp (I+P+header+side,
  AR + entropy coder) is a later stage.

Output example:
    ``{"sets": {"HEVC-B": {...}, "UVG": {...}}}``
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
SET_DIRS = {"HEVC-B": ("HEVC", "B"), "UVG": ("UVG",)}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p.add_argument("--sets", default="HEVC-B,UVG")
    p.add_argument("--clips", type=int, default=0, help="0 = all clips")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_yuv, frames_to_float, parse_yuv_name
    from wavear.tok_eval import delta_metrics, paired_eval
    from wavear.tok_inflate import build_vae_3d, inflate_args, load_inflated, set_temporal_chunk
    from wavear.tok_metrics import Perceptual, mean_metrics, try_dists
    from wavear.tok_vae import load_vae_2d, schedule_169, to_bcthw

    device = torch.device(args.device)
    schedule = schedule_169()
    perceptual = Perceptual(device=device)
    dists = try_dists(device, chunk=2)

    vae2d, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae2d.to(device).eval()
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=False).to(device)
    load_inflated(vae2d, vae3d)
    set_temporal_chunk(vae3d, args.temporal_chunk)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vae3d.load_state_dict(blob["model"], strict=True)
    vae3d.eval()

    root = Path(args.test_root)
    payload: dict[str, object] = {
        "ckpt": args.ckpt,
        "step": blob.get("step"),
        "frames": args.frames,
        "start": args.start,
        "resize": "1920x1080 -> 1280x720 (bicubic)",
        "scope": "tokenizer reconstruction, bits-only; not the full codec bpp",
        "sets": {},
    }
    for name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        if name not in SET_DIRS:
            raise SystemExit(f"unknown set {name!r}; expected {tuple(SET_DIRS)}")
        files = sorted((root.joinpath(*SET_DIRS[name])).glob("*.yuv"))
        if args.clips:
            files = files[: args.clips]
        if not files:
            raise SystemExit(f"no .yuv under {root.joinpath(*SET_DIRS[name])}")
        rows = []
        for i, path in enumerate(files):
            info = parse_yuv_name(str(path))
            raw = decode_yuv(
                str(path), args.frames, args.start, **info
            )
            frames = to_bcthw(frames_to_float(raw, device=device))
            m2, m3 = paired_eval(
                vae2d,
                vae3d,
                frames,
                schedule,
                perceptual=perceptual,
                dists=dists,
            )
            rows.append(
                {
                    "clip": path.name,
                    "source": info,
                    "two_d": m2.as_dict(),
                    "three_d": m3,
                }
            )
            print(f"[{name} {i + 1}/{len(files)}] {path.name}", flush=True)
        two_d = mean_metrics([r["two_d"] for r in rows])
        three_d = mean_metrics([r["three_d"] for r in rows])
        payload["sets"][name] = {  # type: ignore[index]
            "clips": len(rows),
            "files": [r["clip"] for r in rows],
            "two_d": two_d,
            "three_d": three_d,
            "delta_3d_minus_2d": delta_metrics(two_d, three_d),
            "rows": rows,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "sets"}, indent=2))
    for name, block in payload["sets"].items():  # type: ignore[union-attr]
        print(name, json.dumps({k: block[k] for k in ("clips", "two_d", "three_d", "delta_3d_minus_2d")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
