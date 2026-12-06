"""Per-frame VAE -> q/bits contract tests (stub quantizer, CPU only).

The real quantizer (``vae.quantizer``) needs the VAE weights and CUDA, so this
test uses a deterministic sign quantizer with the same call signature.  What is
pinned here is the *contract*:

* every cell gets ``q`` at its native scale and ``bits`` with ``N_k`` tokens;
* the code-sum used as AR input is the same two-stage interpolation that
  ``flip_requant`` performs (accumulate at the finest scale, then resample);
* ``bits -> codes`` reproduces ``q`` without the encoder, which is what makes
  a bitstream decoder possible at all.
"""

from __future__ import annotations

import pytest
import torch

from wavear.grid import Grid, Scale
from wavear.token import (
    check_clip_codes,
    codesum_at,
    encode_clip,
    encode_frame,
    same_frame_cells,
    scale_schedule,
    bits_to_codes,
)


class SignLfq:
    """Stand-in for ``vae.quantizer.lfq``: 1 bit per channel, deterministic."""

    def __call__(self, residual: torch.Tensor):
        # residual: (B, d, 1, h, w) -> bits (B, 1, h, w, d), codes (B, d, 1, h, w)
        bits = (residual > 0).permute(0, 2, 3, 4, 1)
        codes = (bits.to(residual.dtype) * 2 - 1).permute(0, 4, 1, 2, 3)
        return codes, None, bits, None

    def indices_to_codes(self, bits: torch.Tensor, label_type: str = "bit_label"):
        assert label_type == "bit_label"
        return (bits.to(torch.float32) * 2 - 1).permute(0, 4, 1, 2, 3)


class SignQuantizer:
    """Stand-in for ``vae.quantizer`` (modes + ``lfq`` module)."""

    z_interplote_up = "trilinear"
    z_interplote_down = "area"

    def __init__(self) -> None:
        self.lfq = SignLfq()


def tiny_grid(frames: int = 3, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def test_encode_frame_shapes() -> None:
    grid = tiny_grid()
    schedule = scale_schedule(grid)
    assert schedule == ((1, 1, 1), (1, 2, 2), (1, 3, 3))
    raw = torch.randn(2, 4, 3, 3)
    q_list, bits_list = encode_frame(SignQuantizer(), raw, schedule)
    for k, (q, bits) in enumerate(zip(q_list, bits_list)):
        h, w = grid.scale(k).height, grid.scale(k).width
        assert q.shape == (2, 4, h, w)
        assert bits.shape == (2, h * w, 4)


def test_encode_clip_keys_every_cell() -> None:
    grid = tiny_grid(frames=3)
    schedule = scale_schedule(grid)
    raw = torch.randn(1, 3, 4, 3, 3)
    codes = encode_clip(SignQuantizer(), raw, schedule)
    check_clip_codes(codes, grid)
    assert set(codes.q_by_cell) == set(grid.all_cells())
    assert codes.describe()["frames"] == 3
    assert codes.describe()["finest"] == (1, 3, 3)


def test_codesum_matches_two_stage_interpolation() -> None:
    import torch.nn.functional as F

    grid = tiny_grid()
    schedule = scale_schedule(grid)
    raw = torch.randn(1, 4, 3, 3)
    q_list, _ = encode_frame(SignQuantizer(), raw, schedule)
    q_by_cell = {(k, 0): q for k, q in enumerate(q_list)}

    for k in (1, 2):
        cells = same_frame_cells(grid, (k, 0))
        got = codesum_at(q_by_cell, grid, (k, 0), cells)
        expected = None
        for src in cells:
            up = F.interpolate(
                q_by_cell[src].unsqueeze(2), size=(1, 3, 3), mode="trilinear"
            )
            expected = up if expected is None else expected + up
        expected = F.interpolate(
            expected, size=(1, k + 1, k + 1), mode="trilinear"
        ).squeeze(2)
        assert torch.equal(got, expected), f"code-sum mismatch at scale {k}"


def test_codesum_of_k0_is_empty() -> None:
    grid = tiny_grid()
    assert same_frame_cells(grid, (0, 0)) == ()
    assert codesum_at({}, grid, (0, 0), ()) is None


def test_bits_round_trip_reproduces_q() -> None:
    grid = tiny_grid()
    schedule = scale_schedule(grid)
    quantizer = SignQuantizer()
    raw = torch.randn(1, 4, 3, 3)
    q_list, bits_list = encode_frame(quantizer, raw, schedule)
    for q, bits in zip(q_list, bits_list):
        h, w = q.shape[-2:]
        restored = bits_to_codes(quantizer, bits, h, w)
        assert torch.equal(restored, q), "bits must determine q without the encoder"


def test_codesum_rejects_missing_source() -> None:
    grid = tiny_grid()
    with pytest.raises(KeyError):
        codesum_at({}, grid, (1, 0), [(0, 0)])


def test_check_clip_codes_catches_wrong_shape() -> None:
    grid = tiny_grid(frames=2)
    schedule = scale_schedule(grid)
    codes = encode_clip(SignQuantizer(), torch.randn(1, 2, 4, 3, 3), schedule)
    check_clip_codes(codes, grid)
    codes.q_by_cell[(2, 0)] = torch.randn(1, 4, 2, 2)
    with pytest.raises(ValueError):
        check_clip_codes(codes, grid)
