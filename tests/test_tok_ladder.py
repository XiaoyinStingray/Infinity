"""T1 ladder: truncation, nominal bits accounting, aggregation."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_ladder import aggregate_ladder, check_k_txs, ladder_for_clip

from tok_tiny import TINY_SCHEDULE, tiny_2d


def test_check_k_txs() -> None:
    assert check_k_txs([3, 1, 2, 2], 3) == (1, 2, 3)
    with pytest.raises(ValueError):
        check_k_txs([0], 3)
    with pytest.raises(ValueError):
        check_k_txs([4], 3)


def test_ladder_rows_and_monotone_rate() -> None:
    vae = tiny_2d()
    frames = torch.randn(1, 3, 2, 16, 16)
    rows = ladder_for_clip(vae, frames, TINY_SCHEDULE, [1, 2, 3], temporal=False)
    assert [r.k_tx for r in rows] == [1, 2, 3]
    bits = [r.rate.nominal_bits for r in rows]
    assert bits == sorted(bits) and bits[0] < bits[-1]
    # 1 frame x 8 bits x (1 + 4 + 16) tokens for the tiny ladder
    assert bits[-1] == 2 * 8 * (1 + 4 + 16)
    assert rows[-1].rate.pixels == 16 * 16 * 2
    assert rows[-1].metrics.psnr is not None
    assert rows[-1].metrics.lpips is None


def test_ladder_aggregate() -> None:
    vae = tiny_2d()
    frames = torch.randn(1, 3, 2, 16, 16)
    rows = ladder_for_clip(vae, frames, TINY_SCHEDULE, [1, 3], temporal=False)
    agg = aggregate_ladder(rows)
    assert set(agg) == {"1", "3"}
    assert agg["3"]["k_tx"] == 3
    assert agg["3"]["clips"] == 1
    assert agg["3"]["nominal_bits_per_pixel"] > agg["1"]["nominal_bits_per_pixel"]
