"""Per-frame q/bits contract, 16:9 schedule, bits-only round-trip."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_vae import (
    _decoder_forward,
    _encoder_forward,
    assert_identity_quantizer,
    assert_quantizer_contract,
    assert_schedule_169,
    bits_to_q,
    check_codes,
    decode,
    encode_latents,
    grid_169,
    pack_bits,
    quantize_latents,
    schedule_169,
    sum_codes,
    sum_codes_from_cells,
    to_bcthw,
    unpack_bits,
)

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_2d, tiny_pair


def test_schedule_169_is_13_scales_and_45x80() -> None:
    schedule = schedule_169()
    assert len(schedule) == 13
    assert schedule[-1] == (1, 45, 80)
    assert all(t == 1 for t, _, _ in schedule)
    assert_schedule_169(schedule)


def test_assert_schedule_169_rejects_tiny_ladder() -> None:
    with pytest.raises(ValueError):
        assert_schedule_169(TINY_SCHEDULE)


def test_quantizer_contract_on_tiny_model() -> None:
    vae = tiny_2d()
    assert_identity_quantizer(vae, codebook_dim=8)
    assert_quantizer_contract(vae)
    with pytest.raises(AssertionError):
        assert_identity_quantizer(vae, codebook_dim=32)


def test_per_frame_q_bits_shapes() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=2, frames=3)
    with torch.no_grad():
        latents = encode_latents(vae, frames, temporal=False)
        codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    assert latents.shape == (2, 8, 3, 4, 4)
    for k, (t, h, w) in enumerate(TINY_SCHEDULE):
        assert codes.q_by_cell[(k, 0)].shape == (2, 8, h, w)
        assert codes.bits_by_cell[(k, 0)].shape == (2, h * w, 8)
    assert set(codes.q_by_cell) == {(k, t) for k in range(3) for t in range(3)}


def test_bits_rebuild_q_without_encoder() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=2)
    with torch.no_grad():
        latents = encode_latents(vae, frames, temporal=False)
        codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
        rebuilt = bits_to_q(codes, vae)
    for cell, q in codes.q_by_cell.items():
        # q from the forward path is ``z + (qhat - z).detach()``; rebuilding
        # from bits is ``qhat``.  The two differ by the straight-through
        # rounding (~1 ULP), not by the code itself.
        assert torch.allclose(rebuilt.q_by_cell[cell], q, atol=1e-6, rtol=0), cell
        assert (rebuilt.q_by_cell[cell] - q).abs().max().item() <= 1e-6, cell


def test_sum_codes_matches_encode_frame_accumulation() -> None:
    """The decoder input is the same two-stage interpolation as flip_requant."""
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=2)
    with torch.no_grad():
        latents = encode_latents(vae, frames, temporal=False)
        codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
        summed = sum_codes(
            [[codes.q_by_cell[(k, t)] for k in range(3)] for t in range(2)],
            TINY_SCHEDULE,
        )
        from wavear.token import encode_frame

        # independent accumulation, same formula
        q_list, _ = encode_frame(vae.quantizer, latents[:, :, 0], TINY_SCHEDULE)
        import torch.nn.functional as F

        acc = 0
        for q in q_list:
            acc = acc + F.interpolate(q.unsqueeze(2), size=(1, 4, 4), mode="trilinear")
        assert torch.equal(summed[:, :, 0], acc.squeeze(2))
    assert summed.shape == (1, 8, 2, 4, 4)


def test_truncated_prefix_drops_scales() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=2)
    with torch.no_grad():
        latents = encode_latents(vae, frames, temporal=False)
        codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
        full = sum_codes_from_cells(codes)
        only_coarse = sum_codes_from_cells(codes, k_tx=1)
    assert full.shape == only_coarse.shape == (1, 8, 2, 4, 4)
    assert (full - only_coarse).abs().max().item() > 0.0


def test_decode_shapes_2d_and_bits_only() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=3)
    with torch.no_grad():
        latents = encode_latents(vae, frames, temporal=False)
        codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)

        payload = pack_bits(codes)
        from_bits = unpack_bits(codes, payload)
        rebuilt = bits_to_q(from_bits, vae)
        summed = sum_codes_from_cells(rebuilt)
        recon = decode(vae, summed, temporal=False)
    assert recon.shape == (1, 3, 3, 16, 16)
    assert torch.isfinite(recon).all()
    assert recon.min() >= -1.0 and recon.max() <= 1.0


def test_grid_169() -> None:
    grid = grid_169(frames=33)
    assert grid.frames == 33
    assert grid.num_scales == 13
    assert grid.scale(12).height == 45 and grid.scale(12).width == 80
    assert grid.tokens_per_frame == 10936


def test_5d_latent_is_required() -> None:
    vae = tiny_2d()
    with pytest.raises(ValueError):
        quantize_latents(vae, torch.randn(1, 8, 4, 4), TINY_SCHEDULE)


def test_load_audit_ignores_quantize_alias() -> None:
    from wavear.tok_vae import _filter_missing

    present = {"quantizer.lfq.mask", "quantize.lfq.mask", "encoder.conv_in.conv.weight"}
    loaded = {"quantizer.lfq.mask", "encoder.conv_in.conv.weight"}
    assert _filter_missing(present, loaded) == ()
    assert _filter_missing(present | {"decoder.x"}, loaded) == ("decoder.x",)


def test_to_bcthw_layout() -> None:
    x = torch.randn(2, 5, 3, 4, 6)
    y = to_bcthw(x)
    assert y.shape == (2, 3, 5, 4, 6)
    assert torch.equal(y[:, :, 0], x[:, 0])
    with pytest.raises(ValueError):
        to_bcthw(torch.randn(1, 3, 4, 4, 4))


def test_per_block_checkpoint_matches_upstream() -> None:
    """The wavear mirror must be numerically identical to Encoder/Decoder."""
    _, vae, _ = tiny_pair()
    vae.use_checkpoint = True  # only used to select the mirror in encode/decode
    frames = rand_frames(batch=1, frames=3)
    with torch.no_grad():
        ref = vae.encoder(frames)
        got = _encoder_forward(vae.encoder, frames)
        assert torch.allclose(ref, got, atol=1e-6, rtol=0)
    frames.requires_grad_(True)
    ref = vae.encoder(frames)
    got = _encoder_forward(vae.encoder, frames)
    assert torch.allclose(ref, got, atol=1e-6, rtol=0)
    g_ref = torch.autograd.grad(ref.sum(), frames, retain_graph=True)[0]
    g_got = torch.autograd.grad(got.sum(), frames, retain_graph=True)[0]
    assert torch.allclose(g_ref, g_got, atol=1e-6, rtol=1e-5)

    z = torch.randn(1, 8, 3, 4, 4, requires_grad=True)
    ref = vae.decoder(z)
    got = _decoder_forward(vae.decoder, z)
    assert torch.allclose(ref, got, atol=1e-6, rtol=0)
    g_ref = torch.autograd.grad(ref.sum(), z, retain_graph=True)[0]
    g_got = torch.autograd.grad(got.sum(), z, retain_graph=True)[0]
    assert torch.allclose(g_ref, g_got, atol=1e-6, rtol=1e-5)


def test_schedule_for_matches_stock_ladder() -> None:
    """Ladder A/B knob: 0.571 must give the stock 1344x768 grid, 0.5625 ours."""
    from wavear.tok_vae import schedule_169, schedule_for

    ours = schedule_for(0.5625, 13)
    assert ours == schedule_169(13)
    stock = schedule_for(0.571, 13)
    assert stock[-1] == (1, 48, 84), stock[-1]
    assert all(t == 1 for t, _, _ in stock)
