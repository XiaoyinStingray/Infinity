"""Shared paired 2D-vs-3D tokenizer evaluation (val and test tools).

Both sides decode from **bits**; the 2D side rebuilds q from its own bits as
well, so the comparison is bitstream-faithful at the tokenizer level (the full
codec eval with the AR/entropy coder is a later, separate stage).
"""

from __future__ import annotations

import torch

from .tok_metrics import Dists, Perceptual, ReconMetrics, recon_metrics
from .tok_vae import bits_to_q, decode, encode_clip, sum_codes_from_cells


@torch.no_grad()
def paired_eval(
    vae2d,
    vae3d,
    frames: torch.Tensor,
    schedule,
    *,
    perceptual: Perceptual | None = None,
    dists: Dists | None = None,
) -> tuple[ReconMetrics, dict[str, float | None]]:
    """One clip/window: 2D frozen vs 3D checkpoint, same frames, bits-only."""
    if frames.ndim != 5:
        raise ValueError(f"frames must be (B,3,T,H,W), got {tuple(frames.shape)}")
    codes2, _ = encode_clip(vae2d, frames, schedule, temporal=False)
    q2 = bits_to_q(codes2, vae2d)
    summed2 = sum_codes_from_cells(q2)
    recon2 = decode(vae2d, summed2, temporal=False)
    m2 = recon_metrics(frames, recon2, perceptual=perceptual, dists=dists)

    from .tok_train import eval_clip

    m3d = eval_clip(
        vae3d,
        frames,
        schedule,
        i_period=frames.shape[2],
        perceptual=perceptual,
        dists=dists,
    )
    m3 = {key: m3d[key] for key in ("lpips", "dists", "psnr", "t_lpips")}
    return m2, m3


def delta_metrics(
    two_d: dict, three_d: dict
) -> dict[str, float | None]:
    return {
        key: (None if two_d.get(key) is None or three_d.get(key) is None else three_d[key] - two_d[key])
        for key in ("lpips", "dists", "psnr", "t_lpips")
    }
