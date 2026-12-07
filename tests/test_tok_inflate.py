"""3D inflation: last-slice init, T=1 equivalence, causality, I reset."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_inflate import (
    build_vae_3d,
    set_temporal_chunk,
    causal_check,
    i_frame_equivalence,
    inflate_args,
    load_inflated,
    randomize_temporal_slices,
    t1_equivalence,
)
from wavear.tok_vae import encode_latents, quantize_latents

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_2d, tiny_pair


def test_inflation_puts_2d_weights_in_last_slice() -> None:
    vae2d, vae3d, report = tiny_pair()
    assert report.convs_3d > 0
    assert report.copied > 0
    sd2, sd3 = vae2d.state_dict(), vae3d.state_dict()
    inflated = 0
    for key, dst in sd3.items():
        src = sd2[key]
        if dst.ndim == 5 and src.ndim == 4:
            inflated += 1
            assert torch.equal(dst[..., -1, :, :], src)
            assert dst[..., :-1, :, :].abs().max().item() == 0.0
    assert inflated == report.convs_3d


def test_inflate_args_rejects_pixel_shuffle() -> None:
    vae2d = tiny_2d()
    vae2d.args.use_pxsf = True
    with pytest.raises(NotImplementedError):
        inflate_args(vae2d.args)


def test_t1_equivalence_latent_bits_pixels() -> None:
    vae2d, vae3d, _ = tiny_pair()
    frame = torch.randn(2, 3, 16, 16) * 0.5
    result = t1_equivalence(vae2d, vae3d, frame, TINY_SCHEDULE)
    assert result["bits_mismatch_stable"] == 0
    assert result["bits_mismatch_raw"] == 0
    assert result["latent_rel"] <= result["latent_tol"]
    assert result["pixel_mean_abs"] <= result["pixel_mean_tol"]
    assert result["ok"], result


def test_causality_is_real_after_randomizing_temporal_slices() -> None:
    _, vae3d, _ = tiny_pair()
    backups = randomize_temporal_slices(vae3d, seed=0)
    assert len(backups) > 0
    frames = rand_frames(batch=1, frames=4)
    result = causal_check(vae3d, frames, t0=2, schedule=TINY_SCHEDULE, randomize=False)
    assert result["bits_mismatch"] == 0
    assert result["encoder_past_max_abs"] == 0.0
    assert result["decoder_past_max_abs"] <= 1e-6
    assert result["encoder_t0_max_abs"] > 0.0
    assert result["ok"], result


def test_causal_check_restores_the_model() -> None:
    _, vae3d, _ = tiny_pair()
    before = {k: v.detach().clone() for k, v in vae3d.state_dict().items()}
    frames = rand_frames(batch=1, frames=4)
    result = causal_check(vae3d, frames, t0=1, schedule=TINY_SCHEDULE, randomize=True)
    assert result["ok"], result
    after = vae3d.state_dict()
    for key, value in before.items():
        assert torch.equal(value, after[key]), f"causal_check mutated {key}"


def test_i_frame_matches_2d_vae_with_periodic_i() -> None:
    vae2d, vae3d, _ = tiny_pair()
    frames = rand_frames(batch=1, frames=4)
    result = i_frame_equivalence(vae2d, vae3d, frames, i_period=2, schedule=TINY_SCHEDULE)
    assert result["i_frames"] == 2
    assert result["reset_bits_mismatch"] == 0
    assert result["vs2d_bits_mismatch_stable"] == 0
    assert result["ok"], result


def test_inflated_encoder_still_takes_a_clip() -> None:
    _, vae3d, _ = tiny_pair()
    frames = rand_frames(batch=1, frames=3)
    with torch.no_grad():
        latents = encode_latents(vae3d, frames, temporal=True)
        codes, _ = quantize_latents(vae3d, latents, TINY_SCHEDULE)
    assert latents.shape == (1, 8, 3, 4, 4)
    assert set(codes.q_by_cell) == {(k, t) for k in range(3) for t in range(3)}


def test_temporal_chunk_is_equivalent() -> None:
    """Chunking the 3D conv temporal axis must not change the output."""
    _, vae3d, _ = tiny_pair()
    frames = rand_frames(batch=1, frames=4)
    z = torch.randn(1, 8, 4, 4, 4)
    with torch.no_grad():
        ref_h = vae3d.encoder(frames)
        ref_y = vae3d.decoder(z)
        patched = set_temporal_chunk(vae3d, 2)
        got_h = vae3d.encoder(frames)
        got_y = vae3d.decoder(z)
    assert patched > 0
    assert torch.allclose(ref_h, got_h, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_y, got_y, atol=1e-5, rtol=1e-5)
