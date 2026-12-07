#!/usr/bin/env python3
"""T0 gate: load the 2D VAE, 16:9 ladder, per-frame q/bits, bits-only decode.

Runs the real checkpoint; use the project container on G121 (the ffmpeg probe
and CUDA live there).  Exits non-zero when a gate fails.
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


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--clip", default=None, help="a progvc720 clip (720p/16fps)")
    p.add_argument("--t0", type=int, default=0)
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--require-720p", action="store_true", default=True)
    p.add_argument("--allow-resize", dest="require_720p", action="store_false")
    p.add_argument("--out", default="exp/tok_t0/t0.json")
    p.add_argument("--png", default=None, help="optional side-by-side PNG")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import decode_clip, frames_to_float
    from wavear.tok_metrics import rate_of, recon_metrics
    from wavear.tok_vae import (
        assert_identity_quantizer,
        assert_quantizer_contract,
        assert_schedule_169,
        bits_to_q,
        decode,
        encode_clip,
        load_vae_2d,
        q_roundtrip_error,
        schedule_169,
        sum_codes_from_cells,
        to_bcthw,
    )

    report_path = Path(args.out)
    payload: dict[str, object] = {"gate": "T0", "vae": args.vae}
    ok = True

    vae, report = load_vae_2d(args.vae, test_mode=True)
    payload["load"] = report.as_dict()
    ok = ok and report.ok
    if not report.ok:
        payload["ok"] = False
        _write(report_path, payload)
        print(json.dumps(payload, indent=2))
        return 2

    assert_identity_quantizer(vae)
    assert_quantizer_contract(vae)
    schedule = schedule_169()
    assert_schedule_169(schedule)
    vae.to(args.device).eval()

    if args.clip:
        if args.frames < 1:
            raise ValueError("--frames must be >= 1")
        raw = decode_clip(
            args.clip, args.frames, args.t0, require_720p=args.require_720p, seek=args.t0 > 0
        )
    else:
        raw = torch.randint(
            0, 256, (args.frames, 3, 720, 1280), dtype=torch.uint8
        )
        payload["source"] = "synthetic-random"
    frames = to_bcthw(frames_to_float(raw, device=args.device))

    with torch.no_grad():
        codes, latents = encode_clip(vae, frames, schedule, temporal=False)
        q_err = q_roundtrip_error(codes, vae)
        from_bits = bits_to_q(codes, vae)
        summed = sum_codes_from_cells(from_bits)
        recon = decode(vae, summed, temporal=False)
        metrics = recon_metrics(frames, recon)

    shapes = {
        "latents": list(latents.shape),
        "finest_latent": list(latents.shape[-2:]),
        "scales": len(schedule),
        "q_finest": list(codes.q_by_cell[(12, 0)].shape)
        if len(schedule) == 13
        else list(codes.q_by_cell[(len(schedule) - 1, 0)].shape),
        "bits_finest": list(codes.bits_by_cell[(len(schedule) - 1, 0)].shape),
    }
    rate = rate_of(
        codes.bits_by_cell,
        height=frames.shape[-2],
        width=frames.shape[-1],
        frames=frames.shape[2],
        num_scales=len(schedule),
    )
    payload.update(
        {
            "schedule": schedule,
            "shapes": shapes,
            "q_roundtrip_max_abs": q_err,
            "recon": metrics.as_dict(),
            "rate": rate.as_dict(),
            "source_frames": args.frames,
        }
    )
    checks = {
        "scales_13": len(schedule) == 13,
        "finest_45x80": tuple(shapes["finest_latent"]) == (45, 80),
        "d_vae_32": shapes["latents"][1] == 32,
        "d_bits_32": shapes["bits_finest"][-1] == 32,
        "q_roundtrip_1e-6": q_err <= 1e-6,
        "recon_shape": tuple(recon.shape) == tuple(frames.shape),
        "recon_finite": bool(torch.isfinite(recon).all()),
    }
    payload["checks"] = checks
    ok = ok and all(checks.values())
    payload["ok"] = bool(ok)

    if args.png:
        from torchvision.utils import save_image

        grid = torch.cat([frames[0, :, 0], recon[0, :, 0]], dim=-1)
        save_image((grid + 1) / 2, args.png)

    _write(report_path, payload)
    print(json.dumps(payload, indent=2))
    return 0 if ok else 1


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
