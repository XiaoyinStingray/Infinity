"""3D inflation of the Infinity 2D VAE, causal and τ=1 (PLAN §2.2).

VideoAR §4.1 inflation, adapted to ``infinity/models/bsq_vae``:

* every ``Conv2d`` becomes ``Conv3d`` with kernel ``(3,3,3)``;
* the 2D kernel goes into the **temporally last** slice (``w[..., -1, :, :]``),
  the other temporal slices start at zero;
* ``temporal_patch_size = 1`` removes temporal downsampling (``τ = 1``);
* ``Normalize(norm_axis='spatial')`` keeps GroupNorm per frame, so no
  temporal statistics leak (and T=1 is structurally equivalent to the 2D VAE,
  even after training).

Why not ``load_cnn(expand=True)``: it repeats the 2D kernel across **all**
temporal slices, which is a different (and non-VideoAR) initialisation.  The
T=1 contract holds either way, but the training start does not.

This module never edits ``infinity/``; it only builds an ``AutoEncoder`` from a
deep copy of the loaded 2D model's args.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

from .tok_vae import (
    ClipCodes,
    decode,
    encode_latents,
    quantize_latents,
    schedule_169,
    sum_codes,
    check_schedule,
)

TEMPORAL_KERNEL = 3


@contextlib.contextmanager
def fp32_strict():
    """Disable TF32 for an exact fp32 2D-vs-3D comparison.

    cuDNN may pick TF32 for conv3d while conv2d uses a different kernel; the
    resulting ~1e-3 relative difference is enough to flip near-zero BSQ bits
    and would make the T=1 gate meaningless.
    """
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


def inflate_args(args2d, *, use_checkpoint: bool = True):
    """Copy the 2D args and flip only what the 3D / τ=1 model needs."""
    if getattr(args2d, "use_pxsf", False):
        raise NotImplementedError(
            "use_pxsf=True uses PixelShuffle on a 5D tensor; the 3D path is not "
            "implemented for it (the 720p VAE has use_pxsf=False)"
        )
    args = copy.deepcopy(args2d)
    args.cnn_type = "3d"
    args.temporal_patch_size = 1
    args.use_checkpoint = use_checkpoint
    args.conv_in_out_2d = "no"
    args.conv_inner_2d = "no"
    args.res_conv_2d = "no"
    args.cnn_attention = "no"
    args.cnn_norm_axis = "spatial"
    args.use_vae = False
    return args


def build_vae_3d(args3d, *, trainable: bool = True) -> nn.Module:
    """Build the inflated model **without** weights (call :func:`load_inflated`)."""
    from infinity.models.bsq_vae.flux_vqgan import AutoEncoder

    model = AutoEncoder(args3d)
    model.train(trainable)
    model.requires_grad_(trainable)
    return model


@dataclass
class InflateReport:
    convs_3d: int
    copied: int
    time_slices_zero: int
    last_slice_matches: int
    keys: int

    def as_dict(self) -> dict[str, int]:
        return {
            "convs_3d": self.convs_3d,
            "copied": self.copied,
            "time_slices_zero": self.time_slices_zero,
            "last_slice_matches": self.last_slice_matches,
            "keys": self.keys,
        }


def inflate_state_dict(
    sd2d: dict[str, torch.Tensor], model3d: nn.Module
) -> tuple[dict[str, torch.Tensor], InflateReport]:
    """Map a 2D state dict onto the 3D module tree (last temporal slice)."""
    target = model3d.state_dict()
    if set(target) != set(sd2d):
        missing = sorted(set(target) - set(sd2d))
        extra = sorted(set(sd2d) - set(target))
        raise KeyError(f"state dict mismatch: missing={missing[:5]} extra={extra[:5]}")

    out: dict[str, torch.Tensor] = {}
    convs = copied = zero_slices = last_ok = 0
    for key, dst in target.items():
        src = sd2d[key]
        if src.shape == dst.shape:
            out[key] = src.detach().clone()
            copied += 1
            continue
        if dst.ndim == 5 and src.ndim == 4:
            if tuple(src.shape[:2]) != tuple(dst.shape[:2]) or tuple(
                src.shape[2:]
            ) != tuple(dst.shape[3:]):
                raise ValueError(
                    f"{key}: cannot inflate {tuple(src.shape)} -> {tuple(dst.shape)}"
                )
            weight = torch.zeros_like(dst)
            weight[..., -1, :, :] = src.detach().to(dst.device)
            out[key] = weight
            convs += 1
            zero_slices += int(weight[..., :-1, :, :].numel())
            last_ok += 1
            continue
        raise ValueError(
            f"{key}: unexpected shape change {tuple(src.shape)} -> {tuple(dst.shape)}"
        )
    return out, InflateReport(
        convs_3d=convs,
        copied=copied,
        time_slices_zero=zero_slices,
        last_slice_matches=last_ok,
        keys=len(target),
    )


def load_inflated(vae2d: nn.Module, vae3d: nn.Module) -> InflateReport:
    """Load the 2D weights into the 3D model and audit the temporal slices."""
    sd2d = vae2d.state_dict()
    sd3d, report = inflate_state_dict(sd2d, vae3d)
    incompatible = vae3d.load_state_dict(sd3d, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(
            f"load_inflated: missing={incompatible.missing_keys[:5]} "
            f"unexpected={incompatible.unexpected_keys[:5]}"
        )
    # second-pass audit: the uniform layout is what makes T=1 exact
    for key, dst in vae3d.state_dict().items():
        src = sd2d[key].to(dst.device)
        if dst.ndim == 5 and src.ndim == 4:
            if not torch.equal(dst[..., -1, :, :], src):
                raise AssertionError(f"{key}: last temporal slice differs from 2D")
            if dst[..., :-1, :, :].abs().max().item() != 0.0:
                raise AssertionError(f"{key}: past temporal slices are not zero")
    return report


def randomize_temporal_slices(model: nn.Module, *, std: float = 0.02, seed: int = 0) -> int:
    """Make the temporal path non-trivial for the causality test.

    At initialisation the past slices are zero, so a non-causal implementation
    could still pass a future-perturbation test.  Randomising them first makes
    the test meaningful.  Only used by diagnostics; never on a training model.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    count = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv3d) and module.kernel_size[0] > 1:
                weight = module.weight
                noise = torch.randn(
                    weight[..., :-1, :, :].shape, generator=gen, dtype=weight.dtype
                ).to(weight.device)
                weight[..., :-1, :, :] = noise * std
                count += 1
    return count


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------
def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.abs().max().clamp_min(1e-8)
    return float(((a - b).abs().max() / denom).item())


def _bits_mismatch(a: ClipCodes, b: ClipCodes) -> tuple[int, int]:
    bad = total = 0
    for cell, bits in a.bits_by_cell.items():
        ref = b.bits_by_cell[cell]
        if bits.shape != ref.shape:
            raise ValueError(f"{cell}: bit shape {tuple(bits.shape)} != {tuple(ref.shape)}")
        bad += int((bits != ref).sum().item())
        total += bits.numel()
    return bad, total


def t1_equivalence(
    vae2d: nn.Module,
    vae3d: nn.Module,
    frame_bchw: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...] | None = None,
    *,
    latent_tol: float = 1e-5,
    pixel_tol: float = 1e-4,
) -> dict[str, object]:
    """Compare the inflated model on a **single frame** against the 2D VAE."""
    schedule = schedule_169() if schedule is None else schedule
    check_schedule(schedule)
    if frame_bchw.ndim != 4:
        raise ValueError(f"frame must be (B,3,H,W), got {tuple(frame_bchw.shape)}")
    frames = frame_bchw.unsqueeze(2)
    with fp32_strict(), torch.no_grad():
        h2 = encode_latents(vae2d, frames, temporal=False)
        h3 = encode_latents(vae3d, frames, temporal=True)
        q2, _ = quantize_latents(vae2d, h2, schedule)
        q3, _ = quantize_latents(vae3d, h3, schedule)
        s2 = sum_codes([[q2.q_by_cell[(k, 0)] for k in range(len(schedule))]], schedule)
        s3 = sum_codes([[q3.q_by_cell[(k, 0)] for k in range(len(schedule))]], schedule)
        y2 = decode(vae2d, s2, temporal=False)
        y3 = decode(vae3d, s3, temporal=True)
    bad, total = _bits_mismatch(q2, q3)
    latent_abs, latent_rel = _max_abs(h3, h2), _rel(h3, h2)
    pixel_abs, pixel_rel = _max_abs(y3, y2), _rel(y3, y2)
    result = {
        "latent_max_abs": latent_abs,
        "latent_rel": latent_rel,
        "pixel_max_abs": pixel_abs,
        "pixel_rel": pixel_rel,
        "bits_mismatch": bad,
        "bits_total": total,
        "latent_tol": latent_tol,
        "pixel_tol": pixel_tol,
        "ok": bool(
            bad == 0 and latent_rel <= latent_tol and pixel_abs <= pixel_tol
        ),
    }
    return result


def i_frame_equivalence(
    vae2d: nn.Module,
    vae3d: nn.Module,
    frames_bcthw: torch.Tensor,
    *,
    i_period: int,
    schedule: tuple[tuple[int, int, int], ...] | None = None,
) -> dict[str, object]:
    """Each GOP's I frame must match the 2D VAE (DESIGN_REPLY §5)."""
    from .tok_vae import encode_clip_gop

    schedule = schedule_169() if schedule is None else schedule
    if frames_bcthw.ndim != 5:
        raise ValueError("frames must be (B,3,T,H,W)")
    with fp32_strict(), torch.no_grad():
        codes3, _ = encode_clip_gop(
            vae3d, frames_bcthw, schedule, temporal=True, i_period=i_period
        )
        worst_latent = 0.0
        bad = total = 0
        for start, _ in _gop_starts(frames_bcthw.shape[2], i_period):
            frame = frames_bcthw[:, :, start]
            h2 = encode_latents(vae2d, frame.unsqueeze(2), temporal=False)
            q2, _ = quantize_latents(vae2d, h2, schedule)
            for k in range(len(schedule)):
                got = codes3.bits_by_cell[(k, start)]
                want = q2.bits_by_cell[(k, 0)]
                bad += int((got != want).sum().item())
                total += want.numel()
            h3 = encode_latents(vae3d, frame.unsqueeze(2), temporal=True)
            worst_latent = max(worst_latent, _rel(h3, h2))
    return {
        "i_frames": len(_gop_starts(frames_bcthw.shape[2], i_period)),
        "bits_mismatch": bad,
        "bits_total": total,
        "latent_rel": worst_latent,
        "ok": bool(bad == 0 and worst_latent <= 1e-5),
    }


def _gop_starts(frames: int, i_period: int) -> list[tuple[int, int]]:
    return [(s, min(s + i_period, frames)) for s in range(0, frames, i_period)]


def causal_check(
    vae3d: nn.Module,
    frames_bcthw: torch.Tensor,
    *,
    t0: int,
    schedule: tuple[tuple[int, int, int], ...] | None = None,
    randomize: bool = True,
    seed: int = 0,
) -> dict[str, object]:
    """Perturb frames ``>= t0`` and require frames ``< t0`` to be unchanged.

    Both the encoder (``q/bits``) and the decoder (pixels) are checked.  When
    ``randomize`` is set, the temporal kernels are filled with small noise
    first, otherwise zero-initialised past slices make the test vacuous.
    """
    schedule = schedule_169() if schedule is None else schedule
    if frames_bcthw.ndim != 5:
        raise ValueError("frames must be (B,3,T,H,W)")
    if not 0 < t0 < frames_bcthw.shape[2]:
        raise ValueError(f"t0 must be in (0, {frames_bcthw.shape[2]})")
    model = copy.deepcopy(vae3d).eval() if randomize else vae3d
    if randomize:
        randomize_temporal_slices(model, seed=seed)

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    noisy = frames_bcthw.clone()
    noisy[:, :, t0:] = torch.randn(
        noisy[:, :, t0:].shape, generator=gen, dtype=noisy.dtype
    ).to(noisy.device)
    with fp32_strict(), torch.no_grad():
        h_a = encode_latents(model, frames_bcthw, temporal=True)
        h_b = encode_latents(model, noisy, temporal=True)
        qa, _ = quantize_latents(model, h_a, schedule)
        qb, _ = quantize_latents(model, h_b, schedule)
        enc_past = max(
            _max_abs(qa.q_by_cell[(k, t)], qb.q_by_cell[(k, t)])
            for k in range(len(schedule))
            for t in range(t0)
        )
        enc_at = max(
            _max_abs(qa.q_by_cell[(k, t0)], qb.q_by_cell[(k, t0)])
            for k in range(len(schedule))
        )
        bad, total = 0, 0
        for k in range(len(schedule)):
            for t in range(t0):
                bad += int(
                    (qa.bits_by_cell[(k, t)] != qb.bits_by_cell[(k, t)]).sum().item()
                )
                total += qa.bits_by_cell[(k, t)].numel()

        sa = sum_codes(
            [[qa.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(frames_bcthw.shape[2])],
            schedule,
        )
        sb = sum_codes(
            [[qb.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(frames_bcthw.shape[2])],
            schedule,
        )
        ya = decode(model, sa, temporal=True)
        yb = decode(model, sb, temporal=True)
        dec_past = max(
            _max_abs(ya[:, :, t], yb[:, :, t]) for t in range(t0)
        )
        dec_at = _max_abs(ya[:, :, t0], yb[:, :, t0])
    return {
        "t0": t0,
        "encoder_past_max_abs": enc_past,
        "encoder_t0_max_abs": enc_at,
        "decoder_past_max_abs": dec_past,
        "decoder_t0_max_abs": dec_at,
        "bits_mismatch": bad,
        "bits_total": total,
        "ok": bool(bad == 0 and enc_past == 0.0 and dec_past <= 1e-6 and enc_at > 0.0),
    }
