"""T3 loss terms: rec, temporal (GOP mask), BSQ entropy, fail-loud GAN."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_loss import (
    TokLossWeights,
    commitment_loss,
    entropy_loss,
    gan_loss,
    gop_pair_mask,
    lecam_loss,
    rec_loss,
    temporal_loss,
    tok3_loss,
)
from wavear.tok_vae import encode_latents, quantize_latents

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_2d


def test_rec_loss_zero_for_identical() -> None:
    x = torch.randn(1, 3, 2, 16, 16)
    assert rec_loss(x, x).item() == 0.0
    assert rec_loss(x, x + 0.1).item() > 0.0


def test_temporal_loss_zero_for_identical_and_positive_for_shift() -> None:
    x = torch.randn(1, 3, 4, 16, 16)
    same = temporal_loss(x, x, w_l1=1.0, w_perc=0.0)
    assert same["temporal_l1"].item() == 0.0
    shifted = torch.roll(x, shifts=1, dims=2)
    bad = temporal_loss(x, shifted, w_l1=1.0, w_perc=0.0)
    assert bad["temporal_l1"].item() > 0.0


def test_temporal_latent_term() -> None:
    gt = torch.randn(1, 8, 4, 4, 4)
    rec = gt + 0.1
    out = temporal_loss(
        gt.new_zeros(1, 3, 4, 8, 8),  # pixel tensors unused for the latent term
        gt.new_zeros(1, 3, 4, 8, 8),
        latent_gt=gt,
        latent_rec=rec,
        w_l1=0.0,
        w_perc=0.0,
        w_latent=1.0,
    )
    # a constant offset cancels in the difference, so the latent term is 0
    assert out["temporal_latent"].item() == pytest.approx(0.0, abs=1e-6)
    rec2 = torch.roll(gt, shifts=1, dims=2)
    out2 = temporal_loss(
        gt.new_zeros(1, 3, 4, 8, 8),
        gt.new_zeros(1, 3, 4, 8, 8),
        latent_gt=gt,
        latent_rec=rec2,
        w_l1=0.0,
        w_perc=0.0,
        w_latent=1.0,
    )
    assert out2["temporal_latent"].item() > 0.0


def test_gop_pair_mask_drops_the_crossing_pair() -> None:
    mask = gop_pair_mask(4, 2)
    assert mask.shape == (1, 3)
    assert mask.tolist() == [[True, False, True]]
    assert gop_pair_mask(33, 33).all()


def test_masked_temporal_pairs_are_ignored() -> None:
    x = torch.randn(1, 3, 4, 16, 16)
    shifted = torch.roll(x, shifts=1, dims=2)
    mask = torch.zeros(1, 3, dtype=torch.bool)
    out = temporal_loss(x, shifted, gop_mask=mask, w_l1=1.0, w_perc=0.0)
    assert out["temporal_l1"].item() == 0.0


def test_entropy_loss_uses_repo_lfq() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=2)
    latents = encode_latents(vae, frames, temporal=False)
    latents.requires_grad_(True)
    _, residuals = quantize_latents(
        vae, latents, TINY_SCHEDULE, return_residuals=True
    )
    out = entropy_loss(vae.quantizer.lfq, residuals, gamma=1.0)
    assert torch.isfinite(out["entropy"])
    out["entropy"].backward()
    assert latents.grad is not None and torch.isfinite(latents.grad).all()


def test_tok3_loss_combines_without_perceptual() -> None:
    x = torch.randn(1, 3, 4, 16, 16)
    weights = TokLossWeights(rec=1.0, temporal_l1=0.5)
    terms = tok3_loss(x, x, weights=weights)
    assert terms.total.item() == pytest.approx(0.0)
    assert set(terms.parts) >= {"rec", "temporal_l1", "total"}


def test_gan_lecam_commitment_fail_loudly() -> None:
    with pytest.raises(NotImplementedError):
        gan_loss()
    with pytest.raises(NotImplementedError):
        lecam_loss()
    with pytest.raises(NotImplementedError):
        commitment_loss()
    with pytest.raises(NotImplementedError):
        TokLossWeights(gan=1.0).check()


def test_entropy_without_residuals_raises() -> None:
    x = torch.randn(1, 3, 2, 16, 16)
    with pytest.raises(ValueError):
        tok3_loss(x, x, weights=TokLossWeights(entropy=1.0))
