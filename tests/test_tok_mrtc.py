"""MRTC math: prefix plan, λ_k, hard suffix, gradient routing."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from wavear.grid import Grid, Scale
from wavear.mrtc import (
    MrtcObjective,
    MrtcWeights,
    PrefixPlan,
    TeacherForcedFrame,
    bits_nll_bits,
    gop_plan,
    lambda_k,
    mean_rate_bits,
    rate_bits_from,
    sample_k_tx,
)
from wavear.tok_vae import encode_latents, quantize_latents

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_2d


def tiny_grid(frames: int = 3) -> Grid:
    return Grid(
        scales=(Scale(0, 1, 1), Scale(1, 2, 2), Scale(2, 4, 4)),
        frames=frames,
    )


def test_prefix_plan_counts_and_cells() -> None:
    plan = gop_plan(tiny_grid(3), k_tx=1, i_period=3)
    assert plan.i_flags == (True, False, False)
    assert plan.target_tx_tokens(0) == 21
    assert plan.target_tx_tokens(1) == 1
    assert plan.tx_tokens() == 23
    assert len(plan.tx_cells(0)) == 3
    assert plan.tx_cells(1) == ((0, 1),)
    assert plan.suffix_cells(1) == ((1, 1), (2, 1))
    assert plan.suffix_cells(0) == ()
    assert plan.is_tx((2, 0)) and not plan.is_tx((1, 1))


def test_prefix_plan_validation() -> None:
    with pytest.raises(ValueError):
        PrefixPlan(grid=tiny_grid(2), k_tx=0, i_flags=(True, False))
    with pytest.raises(ValueError):
        PrefixPlan(grid=tiny_grid(2), k_tx=2, i_flags=(False, False))
    with pytest.raises(ValueError):
        PrefixPlan(grid=tiny_grid(3), k_tx=1, i_flags=(True, False))


def test_lambda_k_matches_eq7() -> None:
    plan = gop_plan(tiny_grid(3), k_tx=2, i_period=3)
    # N_t(k) = tokens of the target frame with s < k_tx: 1*1 + 2*2 = 5
    assert plan.target_tx_tokens(1) == 5
    assert plan.tx_tokens() == 21 + 5 + 5  # clip-level count is NOT the denominator
    assert lambda_k(c=1.0, lambda_star=0.1, plan=plan) == pytest.approx(0.1 / 5)
    assert lambda_k(c=2.0, lambda_star=0.1, plan=plan, target=2) == pytest.approx(0.2 / 5)
    with pytest.raises(ValueError):
        lambda_k(c=1.0, lambda_star=0.1, plan=plan, target=0)


def test_lambda_k_rejects_negative_and_i_target() -> None:
    plan = gop_plan(tiny_grid(2), k_tx=1, i_period=2)
    with pytest.raises(ValueError):
        lambda_k(c=1.0, lambda_star=-0.1, plan=plan)
    with pytest.raises(ValueError):
        lambda_k(c=1.0, lambda_star=0.1, plan=plan, target=0)


def test_sample_k_tx_range() -> None:
    rng = np.random.default_rng(0)
    draws = {sample_k_tx(rng, 5) for _ in range(50)}
    assert draws <= {1, 2, 3, 4, 5}
    assert min(draws) >= 1


def test_bits_nll_bits() -> None:
    logits = torch.zeros(1, 2, 3, 2)
    bits = torch.zeros(1, 2, 3)
    assert bits_nll_bits(logits, bits).sum().item() == pytest.approx(6.0)
    sharp = torch.tensor([0.0, 10.0])
    logits = sharp.view(1, 1, 1, 2).expand(1, 2, 3, 2)
    ones = torch.ones(1, 2, 3)
    zeros = torch.zeros(1, 2, 3)
    assert bits_nll_bits(logits, ones).sum().item() < 1e-2
    assert bits_nll_bits(logits, zeros).sum().item() == pytest.approx(6 * 10 / math.log(2), rel=1e-4)


def _toy_logits(codes) -> dict:
    from wavear.grid import Cell

    out = {}
    for cell, q in codes.q_by_cell.items():
        x = q.flatten(2).transpose(1, 2).unsqueeze(-1)
        out[cell] = torch.cat([-x, x], dim=-1)
    return out


def test_mrtc_step_gradient_only_through_prefix() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=3)
    latents = encode_latents(vae, frames, temporal=False).requires_grad_(True)
    codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    plan = gop_plan(tiny_grid(3), k_tx=1, i_period=3)
    ar = TeacherForcedFrame(logits_by_cell=_toy_logits(codes))
    obj = MrtcObjective(vae, TINY_SCHEDULE, temporal=False, i_period=3)

    out = obj.step(
        codes=codes,
        target_frame=1,
        ar=ar,
        gt_frames=frames,
        plan=plan,
        lambda_star=0.1,
        weights=MrtcWeights(l1=1.0),
    )
    assert torch.isfinite(out.total)
    assert out.rate_bits.item() > 0.0
    assert out.lambda_k == pytest.approx(0.1 / plan.target_tx_tokens(1))
    assert out.parts["lambda_denominator_tokens"] == float(plan.target_tx_tokens(1))
    assert all(not b.requires_grad for b in out.suffix_bits.values())
    assert set(out.suffix_bits) == {(1, 1), (2, 1)}

    out.total.backward()
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()
    # a gradient exists for the transmitted cell of the target frame
    grad = latents.grad[:, :, 1]
    assert grad.abs().sum().item() > 0.0
    # the target frame's suffix codes are not in the graph
    assert all(not q.requires_grad for q in obj.suffix_q(ar, plan, 1).values())


def test_mean_rate_and_rate_bits_agree() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=2)
    latents = encode_latents(vae, frames, temporal=False)
    codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    plan = gop_plan(tiny_grid(2), k_tx=2, i_period=2)
    logits = _toy_logits(codes)
    total = rate_bits_from(logits, codes.bits_by_cell, plan, 1)
    mean = mean_rate_bits(logits, codes.bits_by_cell, plan, 1)
    assert mean.item() == pytest.approx(total.item() / plan.target_tx_tokens(1))


def test_weights_validation() -> None:
    with pytest.raises(ValueError):
        MrtcWeights(l1=0.0).check()
    with pytest.raises(ValueError):
        MrtcWeights(l1=-1.0).check()


def test_mrtc_targets_a_p_frame_only() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=3)
    latents = encode_latents(vae, frames, temporal=False)
    codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    plan = gop_plan(tiny_grid(3), k_tx=1, i_period=3)
    ar = TeacherForcedFrame(logits_by_cell=_toy_logits(codes))
    obj = MrtcObjective(vae, TINY_SCHEDULE, temporal=False, i_period=3)
    with pytest.raises(ValueError):
        obj.step(
            codes=codes,
            target_frame=0,
            ar=ar,
            gt_frames=frames,
            plan=plan,
            lambda_star=0.1,
            weights=MrtcWeights(l1=1.0),
        )


def test_temporal_is_required_at_construction() -> None:
    with pytest.raises(TypeError):
        MrtcObjective(tiny_2d(), TINY_SCHEDULE)  # type: ignore[call-arg]


def test_delete_ctx_is_detached() -> None:
    from wavear.tok_train import detach_context

    frames = torch.randn(1, 3, 4, 16, 16, requires_grad=True)
    out = detach_context(frames, 2)
    assert out.shape == frames.shape
    out.sum().backward()
    assert frames.grad is not None
    assert frames.grad[:, :, :2].abs().sum().item() == 0.0
    assert frames.grad[:, :, 2:].abs().sum().item() > 0.0


def test_decode_window_respects_gop_and_ctx() -> None:
    obj = MrtcObjective(tiny_2d(), TINY_SCHEDULE, temporal=False, i_period=4, ctx=2)
    plan = gop_plan(tiny_grid(8), k_tx=1, i_period=4)
    assert obj.decode_frames(plan, 1) == (0, 1)
    assert obj.decode_frames(plan, 3) == (1, 2, 3)
    assert obj.decode_frames(plan, 5) == (4, 5)


def test_frame_offset_matches_full_clip_window() -> None:
    """A windowed step with ``frame_offset`` equals the full-clip call."""
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=4)
    latents = encode_latents(vae, frames, temporal=False)
    codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    plan = gop_plan(tiny_grid(4), k_tx=1, i_period=4)
    ar = TeacherForcedFrame(logits_by_cell=_toy_logits(codes))
    obj = MrtcObjective(vae, TINY_SCHEDULE, temporal=False, i_period=4, ctx=2)
    weights = MrtcWeights(l1=1.0, temporal_l1=0.5)

    full = obj.step(
        codes=codes,
        target_frame=3,
        ar=ar,
        gt_frames=frames,
        plan=plan,
        lambda_star=0.1,
        weights=weights,
        temporal_pairs="target",
    )
    # same frames from the decoder window (1, 2, 3) as a local (0, 1, 2) tensor
    windowed = obj.step(
        codes=codes,
        target_frame=3,
        ar=ar,
        gt_frames=frames[:, :, 1:],
        plan=plan,
        lambda_star=0.1,
        weights=weights,
        temporal_pairs="target",
        frame_offset=1,
    )
    assert windowed.parts["l1"] == pytest.approx(full.parts["l1"], rel=1e-6)
    assert windowed.parts["temporal_l1"] == pytest.approx(
        full.parts["temporal_l1"], rel=1e-5
    )
    with pytest.raises(ValueError):
        obj.step(
            codes=codes,
            target_frame=3,
            ar=ar,
            gt_frames=frames[:, :, 2:],
            plan=plan,
            lambda_star=0.1,
            weights=weights,
            frame_offset=2,
        )


def test_temporal_pairs_target_uses_only_last_pair() -> None:
    vae = tiny_2d()
    frames = rand_frames(batch=1, frames=4)
    latents = encode_latents(vae, frames, temporal=False)
    codes, _ = quantize_latents(vae, latents, TINY_SCHEDULE)
    plan = gop_plan(tiny_grid(4), k_tx=1, i_period=4)
    ar = TeacherForcedFrame(logits_by_cell=_toy_logits(codes))
    obj = MrtcObjective(vae, TINY_SCHEDULE, temporal=False, i_period=4, ctx=2)
    weights = MrtcWeights(l1=1.0, temporal_l1=1.0)
    kwargs = dict(
        codes=codes,
        target_frame=3,
        ar=ar,
        gt_frames=frames,
        plan=plan,
        lambda_star=0.0,
        weights=weights,
    )
    all_pairs = obj.step(**kwargs, temporal_pairs="all")
    target_pair = obj.step(**kwargs, temporal_pairs="target")
    assert all_pairs.parts["temporal_l1"] != pytest.approx(
        target_pair.parts["temporal_l1"], rel=1e-9
    )
    assert target_pair.parts["temporal_l1"] > 0.0
    with pytest.raises(ValueError):
        obj.step(**kwargs, temporal_pairs="bogus")
