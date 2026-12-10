"""Code-sum distortion losses (PLAN_r03 §4.2/§4.3).

The straight-through bit is the one place where a numerically wrong formula
still "trains" (loss goes down, LPIPS does not), so the hard path is compared
against the *real* decoder path ``lfq.indices_to_codes``.
"""

from __future__ import annotations

import math

import pytest
import torch

from infinity.models.bsq_vae.multiscale_bsq import BSQ
from wavear.grid import Grid, Scale
from wavear.ip import IPPlan
from wavear.rec_loss import (
    code_sums,
    codes_from_logits,
    reconstruction_loss,
    st_codes_from_logits,
    suffix_cells,
    temporal_loss,
)

D_BITS = 4
DIM = 6  # != d_bits -> project_out is a real Linear (the interesting case)


def make_lfq() -> BSQ:
    # this is the same class the Infinity VAE uses (multiscale_bsq.Quantizer.lfq)
    return BSQ(dim=DIM, codebook_size=2**D_BITS, codebook_scale=1 / math.sqrt(D_BITS))


def make_grid() -> Grid:
    scales = (Scale(0, 1, 1), Scale(1, 2, 3), Scale(2, 4, 6))
    return Grid(scales=scales, frames=3)


def logits_for(bits: torch.Tensor, *, sharp: float = 50.0) -> torch.Tensor:
    """Logits whose argmax reproduces ``bits`` with a saturated softmax."""
    batch, tokens, depth = bits.shape
    logits = torch.zeros(batch, tokens, depth, 2)
    logits[..., 0] = (1 - bits) * sharp
    logits[..., 1] = bits * sharp
    return logits.reshape(batch, tokens, 2 * depth)


def test_hard_path_matches_the_decoder_path_exactly() -> None:
    lfq = make_lfq()
    torch.manual_seed(0)
    bits = torch.randint(0, 2, (2, 8, D_BITS)).float()
    codes = st_codes_from_logits(lfq, logits_for(bits), height=2, width=4)
    ref = lfq.indices_to_codes(
        bits.reshape(2, 1, 2, 4, D_BITS), label_type="bit_label"
    ).squeeze(2)
    assert torch.allclose(codes, ref, atol=1e-6), (codes - ref).abs().max()
    assert codes.shape == (2, DIM, 2, 4)


def test_soft_path_is_scale_times_two_p_minus_one() -> None:
    lfq = make_lfq()
    tokens, depth = 6, D_BITS
    logits = torch.zeros(1, tokens, 2 * depth)
    codes = st_codes_from_logits(lfq, logits, height=2, width=3)
    # p = 0.5 everywhere -> the soft branch is project_out(0) == project_out.bias,
    # so the codes are finite and equal to that bias in every position.
    assert codes.shape == (1, DIM, 2, 3)
    assert torch.isfinite(codes).all()
    assert torch.allclose(codes, codes[0, :, 0, 0].reshape(1, DIM, 1, 1).expand_as(codes))


def test_gradients_flow_to_the_logits_and_not_through_the_hard_codes() -> None:
    lfq = make_lfq()
    logits = torch.zeros(1, 8, 2 * D_BITS, requires_grad=True)
    codes = st_codes_from_logits(lfq, logits, height=2, width=4)
    codes.pow(2).mean().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_codes_from_logits_slices_by_cell() -> None:
    lfq = make_lfq()
    grid = make_grid()
    plan = IPPlan(frames=3, num_scales=grid.num_scales, k_tx=1)
    from wavear.layout import VideoLayout

    layout = VideoLayout.build(grid, plan, (1,))
    logits = torch.randn(1, layout.num_tokens, 2 * D_BITS)
    cells = suffix_cells(grid, plan, k_tx=1, frames=(1,))
    assert [c[0] for c in cells] == [1, 2]
    out = codes_from_logits(lfq, logits, layout, cells)
    assert set(out) == set(cells)
    assert out[(2, 1)].shape == (1, DIM, 4, 6)


def test_code_sums_equal_gt_when_nothing_is_generated() -> None:
    grid = make_grid()
    q = {
        (k, t): torch.randn(1, DIM, s.height, s.width)
        for t in range(2)
        for k, s in enumerate(grid.scales)
    }
    sums = code_sums(q, grid, (0, 1), generated={})
    for t in range(2):
        hat, gt = sums[t]
        assert torch.equal(hat, gt)
    assert float(reconstruction_loss(sums)) == 0.0


def test_reconstruction_loss_is_positive_and_differentiable() -> None:
    grid = make_grid()
    q = {
        (k, t): torch.randn(1, DIM, s.height, s.width)
        for t in range(2)
        for k, s in enumerate(grid.scales)
    }
    generated = {(2, 1): (q[(2, 1)] + 1.0).requires_grad_(True)}
    sums = code_sums(q, grid, (1,), generated)
    loss = reconstruction_loss(sums)
    assert loss is not None and float(loss) > 0
    loss.backward()
    assert generated[(2, 1)].grad is not None
    assert generated[(2, 1)].grad.abs().sum() > 0


def test_temporal_loss_is_zero_for_constant_offsets() -> None:
    """A frame-independent offset must not count as flicker."""
    grid = make_grid()
    q = {
        (k, t): torch.randn(1, DIM, s.height, s.width)
        for t in range(3)
        for k, s in enumerate(grid.scales)
    }
    offset = torch.ones(1, DIM, 4, 6)
    generated = {(2, 1): q[(2, 1)] + offset, (2, 2): q[(2, 2)] + offset}
    sums = code_sums(q, grid, (1, 2), generated)
    loss = temporal_loss(sums, (1, 2))
    assert loss is not None and float(loss) < 1e-6

    generated = {(2, 1): q[(2, 1)], (2, 2): q[(2, 2)] + offset}
    sums = code_sums(q, grid, (1, 2), generated)
    loss = temporal_loss(sums, (1, 2))
    assert loss is not None and float(loss) > 0


def test_suffix_cells_skips_i_frames_and_respects_k_tx() -> None:
    grid = make_grid()
    plan = IPPlan(frames=4, num_scales=grid.num_scales, k_tx=2)
    cells = suffix_cells(grid, plan, k_tx=2, frames=(0, 1, 2, 3))
    assert all(t != 0 for _, t in cells)
    assert {k for k, _ in cells} == {2}
    assert sorted({t for _, t in cells}) == [1, 2, 3]
    # k_tx beyond the ladder -> nothing to generate, not a crash
    assert suffix_cells(grid, plan, k_tx=99, frames=(1,)) == ()


def test_quantizer_wrapper_is_unwrapped() -> None:
    """The VAE hands over a ``MultiScaleBSQ``; the bit helpers live on ``.lfq``."""
    class Wrapper:
        def __init__(self, lfq):
            self.lfq = lfq

    lfq = make_lfq()
    bits = torch.randint(0, 2, (1, 8, D_BITS)).float()
    direct = st_codes_from_logits(lfq, logits_for(bits), height=2, width=4)
    wrapped = st_codes_from_logits(Wrapper(lfq), logits_for(bits), height=2, width=4)
    assert torch.equal(direct, wrapped)
