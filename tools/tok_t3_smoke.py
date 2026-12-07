#!/usr/bin/env python3
"""T3 smoke: 3D inflation, T=1 equivalence, I reset, causality, memory, 1 step.

Gate order (PLAN §6.1):
  1. T=1: inflated q/bits/decode equals the 2D VAE (fp32);
  2. I frame: each GOP's I frame equals the 2D VAE (DESIGN_REPLY §5);
  3. causal: perturbing frames >= t0 leaves frames < t0 bit-identical;
  4. memory ladder T=1/8/33 (bf16, no_grad);
  5. one fwd/bwd step at T=step_frames (bf16 + checkpointing).

Run on G121 inside the project container.  Memory numbers are informational;
1–3 decide pass/fail.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--clip", default=None)
    p.add_argument("--t0", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", default="1,8,33")
    p.add_argument("--step-frames", type=int, default=8)
    p.add_argument("--i-period", type=int, default=4)
    p.add_argument("--causal-size", type=int, default=128,
                   help="center crop for the causality gate (0 = full 720p)")
    p.add_argument("--out", default="exp/tok_t3_smoke/smoke.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.tok_inflate import (
        build_vae_3d,
        causal_check,
        i_frame_equivalence,
        inflate_args,
        load_inflated,
        t1_equivalence,
    )
    from wavear.tok_vae import (
        assert_identity_quantizer,
        assert_schedule_169,
        decode,
        encode_latents,
        load_vae_2d,
        quantize_latents,
        schedule_169,
        sum_codes,
        to_bcthw,
    )

    device = torch.device(args.device)
    schedule = schedule_169()
    assert_schedule_169(schedule)
    payload: dict[str, object] = {"gate": "T3-smoke", "vae": args.vae, "device": args.device}

    # frames: T=33 clip window, or synthetic 720p
    from wavear.data import decode_clip, frames_to_float

    total = max([int(x) for x in args.frames.split(",")] + [4, args.step_frames])
    if args.clip:
        raw = decode_clip(args.clip, total, args.t0, seek=args.t0 > 0)
        payload["clip"] = args.clip
    else:
        raw = torch.randint(0, 256, (total, 3, 720, 1280), dtype=torch.uint8)
        payload["source"] = "synthetic-random"
    all_frames = to_bcthw(frames_to_float(raw, device=device))

    vae2d, report = load_vae_2d(args.vae, test_mode=True)
    payload["load"] = report.as_dict()
    if not report.ok:
        payload["ok"] = False
        _write(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 2
    assert_identity_quantizer(vae2d)
    vae2d.to(device).eval()

    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=True).to(device)
    payload["inflate"] = load_inflated(vae2d, vae3d).as_dict()

    # 1) T=1 equivalence (fp32)
    try:
        result = t1_equivalence(vae2d, vae3d, all_frames[:, :, 0], schedule)
        payload["t1_equivalence"] = result
        gate_t1 = bool(result["ok"])
    except Exception as exc:  # noqa: BLE001
        payload["t1_equivalence"] = {"error": repr(exc), "trace": traceback.format_exc()}
        gate_t1 = False

    # 2) I-frame reset (i_period=2 on 4 frames)
    try:
        frames4 = all_frames[:, :, :4]
        result = i_frame_equivalence(vae2d, vae3d, frames4, i_period=2, schedule=schedule)
        payload["i_frame"] = result
        gate_i = bool(result["ok"])
    except Exception as exc:  # noqa: BLE001
        payload["i_frame"] = {"error": repr(exc), "trace": traceback.format_exc()}
        gate_i = False

    del vae2d
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3) causality (randomised temporal slices, restored afterwards)
    try:
        frames4, causal_schedule, crop = _causal_crop(all_frames[:, :, :4], args.causal_size)
        result = causal_check(
            vae3d, frames4, t0=2, schedule=causal_schedule, randomize=True
        )
        result["crop"] = crop
        result["schedule"] = causal_schedule
        payload["causal"] = result
        gate_causal = bool(result["ok"])
    except Exception as exc:  # noqa: BLE001
        payload["causal"] = {"error": repr(exc), "trace": traceback.format_exc()}
        gate_causal = False

    # 4) memory ladder
    ladder = {}
    for n in [int(x) for x in args.frames.split(",")]:
        if n > all_frames.shape[2]:
            ladder[str(n)] = {"skipped": f"only {all_frames.shape[2]} frames available"}
            continue
        entry = _memory_probe(
            vae3d,
            all_frames[:, :, :n],
            schedule,
            device,
            amp=torch.bfloat16 if device.type == "cuda" else None,
            train_step=False,
        )
        ladder[str(n)] = entry
    payload["memory_no_grad"] = ladder

    # 5) one fwd/bwd step
    entry = _memory_probe(
        vae3d,
        all_frames[:, :, : args.step_frames],
        schedule,
        device,
        amp=torch.bfloat16 if device.type == "cuda" else None,
        train_step=True,
    )
    payload["one_step"] = entry

    payload["gates"] = {"t1": gate_t1, "i_frame": gate_i, "causal": gate_causal}
    payload["ok"] = bool(gate_t1 and gate_i and gate_causal)
    _write(args.out, payload)
    print(json.dumps(payload, indent=2, default=str))
    return 0 if payload["ok"] else 1


def _causal_crop(frames, size: int):
    """Center crop for the causality gate; smaller sizes need a smaller ladder."""
    if not size:
        from wavear.tok_vae import schedule_169

        return frames, schedule_169(), None
    if size >= min(frames.shape[-2:]):
        raise ValueError("--causal-size must be smaller than the frame, or 0")
    if size < 32 or size % 16:
        raise ValueError("--causal-size must be 0 or a multiple of 16 >= 32")
    h, w = frames.shape[-2:]
    y0, x0 = (h - size) // 2, (w - size) // 2
    latent = size // 16
    if latent < 1 or (latent & (latent - 1)):
        raise ValueError("crop latent side must be a power of two")
    schedule = tuple((1, 2**i, 2**i) for i in range(int(latent).bit_length()))
    return frames[..., y0 : y0 + size, x0 : x0 + size], schedule, [size, y0, x0]


def _memory_probe(vae3d, frames, schedule, device, *, amp, train_step: bool) -> dict:
    from wavear.tok_vae import decode, encode_latents, quantize_latents, sum_codes

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    entry: dict[str, object] = {"frames": frames.shape[2], "amp": str(amp), "train_step": train_step}
    try:
        if train_step:
            vae3d.train()
            vae3d.zero_grad(set_to_none=True)
            latents = encode_latents(vae3d, frames, temporal=True, autocast_dtype=amp)
            codes, _ = quantize_latents(vae3d, latents, schedule)
            summed = sum_codes(
                [[codes.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(frames.shape[2])],
                schedule,
            )
            recon = decode(vae3d, summed, temporal=True, autocast_dtype=amp)
            gt = frames[:, :, 1:]
            rec = recon[:, :, 1:]
            loss = (gt - rec).abs().mean() + 0.5 * (
                (gt[:, :, 1:] - gt[:, :, :-1]) - (rec[:, :, 1:] - rec[:, :, :-1])
            ).abs().mean()
            loss.backward()
            total = None
            for p in vae3d.parameters():
                if p.grad is None:
                    continue
                total = p.grad.norm().item() if total is None else total + p.grad.norm().item()
            entry["loss"] = float(loss.detach().item())
            entry["grad_norm_sum"] = float(total or 0.0)
            vae3d.zero_grad(set_to_none=True)
        else:
            vae3d.eval()
            with torch.no_grad():
                latents = encode_latents(vae3d, frames, temporal=True, autocast_dtype=amp)
                codes, _ = quantize_latents(vae3d, latents, schedule)
                summed = sum_codes(
                    [[codes.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(frames.shape[2])],
                    schedule,
                )
                recon = decode(vae3d, summed, temporal=True, autocast_dtype=amp)
        entry["recon_shape"] = list(recon.shape)
        entry["finite"] = bool(torch.isfinite(recon).all())
    except torch.cuda.OutOfMemoryError:
        entry["oom"] = True
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        entry["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return entry


def _write(path: str, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
