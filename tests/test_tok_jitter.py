"""T2 jitter accumulator: flip rate, conditional entropy, merging."""

from __future__ import annotations

import math

import pytest
import torch

from wavear.tok_jitter import (
    JitterAccumulator,
    accumulate_clip,
    merge_state_dicts,
    summary,
)
from wavear.token import ClipCodes

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_2d


def _codes(bits: torch.Tensor, q: torch.Tensor, frames: int = 2, schedule=TINY_SCHEDULE):
    """One scale per entry; ``bits``/``q`` are lists over frames."""
    bits_by_cell = {(0, t): bits[t] for t in range(frames)}
    q_by_cell = {(0, t): q[t] for t in range(frames)}
    return ClipCodes(q_by_cell=q_by_cell, bits_by_cell=bits_by_cell, scale_schedule=schedule)


def test_copying_previous_frame_is_fully_redundant() -> None:
    acc = JitterAccumulator([4], dim=2)
    prev = torch.tensor([[[0, 0], [1, 1], [0, 0], [1, 1]]], dtype=torch.float32)
    cur = prev.clone()
    q = [torch.ones(1, 2, 2, 2), torch.ones(1, 2, 2, 2)]
    codes = _codes([prev, cur], q)
    accumulate_clip(acc, codes)
    out = acc.finalize()[0]
    assert out.flip_rate == 0.0
    assert out.copy_rate == 1.0
    assert out.entropy == pytest.approx(1.0)
    assert out.entropy_cond == pytest.approx(0.0)
    assert out.redundancy == pytest.approx(1.0)
    assert out.delta_bits_per_frame == 0.0
    assert out.latent_rel_drift == pytest.approx(0.0)
    assert out.latent_cos == pytest.approx(1.0)


def test_known_flip_rate_and_entropy() -> None:
    acc = JitterAccumulator([4], dim=1)
    prev = torch.tensor([[[0], [0], [0], [0]]], dtype=torch.float32)
    cur = torch.tensor([[[0], [0], [0], [1]]], dtype=torch.float32)
    q = [torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)]
    codes = _codes([prev, cur], q)
    accumulate_clip(acc, codes)
    out = acc.finalize()[0]
    assert out.flip_rate == pytest.approx(0.25)
    assert out.entropy == pytest.approx(-(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)))
    assert out.delta_bits_per_frame == pytest.approx(
        4 * (-(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)))
    )
    # latent drift: q goes from 1 to 0 -> ||diff||/||prev|| = 1
    assert out.latent_rel_drift == pytest.approx(1.0)


def test_merge_and_state_roundtrip() -> None:
    acc = JitterAccumulator([4], dim=2)
    prev = torch.zeros(1, 4, 2)
    cur = torch.ones(1, 4, 2)
    q = [torch.ones(1, 2, 2, 2), torch.ones(1, 2, 2, 2)]
    accumulate_clip(acc, _codes([prev, cur], q))

    other = JitterAccumulator.from_state_dict(acc.state_dict())
    merged = merge_state_dicts([acc.state_dict(), other.state_dict()])
    out = merged.finalize()[0]
    assert out.frames == 2
    assert out.flip_rate == pytest.approx(1.0)
    assert out.entropy == pytest.approx(0.0)
    # all-ones current frame: no entropy, redundancy is defined as 0
    assert out.redundancy == 0.0


def test_non_adjacent_and_shape_errors() -> None:
    acc = JitterAccumulator([4], dim=2)
    bits = {t: torch.zeros(1, 4, 2) for t in range(3)}
    q = {t: torch.zeros(1, 2, 2, 2) for t in range(3)}
    with pytest.raises(ValueError):
        acc.update(q, bits, t_to=2, t_from=0)
    with pytest.raises(ValueError):
        JitterAccumulator([4], dim=2).merge(JitterAccumulator([5], dim=2))
    with pytest.raises(ValueError):
        JitterAccumulator([4], dim=2).merge(JitterAccumulator([4], dim=3))


def test_summary_keys() -> None:
    acc = JitterAccumulator([4], dim=1)
    prev = torch.zeros(1, 4, 1)
    cur = torch.ones(1, 4, 1)
    accumulate_clip(acc, _codes([prev, cur], [torch.ones(1, 1, 2, 2)] * 2))
    data = summary(acc)
    assert set(data) >= {"per_scale", "flip_rate", "redundancy", "delta_bits_per_frame"}
    assert data["per_scale"]["0"]["tokens"] == 4
