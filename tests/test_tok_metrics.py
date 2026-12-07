"""Metric helpers: rate accounting, PSNR, chunked perceptual averaging."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_metrics import (
    _chunked_mean,
    _flatten_frames,
    mean_metrics,
    psnr,
    rate_of,
)


def test_flatten_frames_4d_and_5d() -> None:
    a = torch.randn(2, 3, 5, 8, 8)
    b = torch.randn(2, 3, 5, 8, 8)
    fa, fb = _flatten_frames(a, b)
    assert fa.shape == (10, 3, 8, 8)
    f4a, f4b = _flatten_frames(a[:, :, 0], b[:, :, 0])
    assert f4a.shape == (2, 3, 8, 8)
    with pytest.raises(ValueError):
        _flatten_frames(a, b[:, :, :4])


def test_chunked_mean_matches_full_mean() -> None:
    a = torch.randn(2, 3, 5, 8, 8)
    b = torch.randn(2, 3, 5, 8, 8)
    fa, fb = _flatten_frames(a, b)

    def per_frame(x, y):
        return (x - y).abs().flatten(1).mean(1, keepdim=True)

    full = per_frame(fa, fb).mean()
    for chunk in (1, 3, 7, 32):
        got = _chunked_mean(per_frame, fa, fb, chunk)
        assert got.item() == pytest.approx(full.item(), rel=1e-6)


def test_psnr_identical() -> None:
    x = torch.rand(1, 3, 2, 8, 8) * 2 - 1
    assert psnr(x, x).item() > 100


def test_rate_of_counts_only_selected_scales() -> None:
    bits = {
        (0, 0): torch.zeros(1, 1, 4, dtype=torch.int),
        (1, 0): torch.zeros(1, 4, 4, dtype=torch.int),
        (2, 0): torch.zeros(1, 16, 4, dtype=torch.int),
    }
    full = rate_of(bits, height=720, width=1280, frames=1)
    assert full.nominal_bits == (1 + 4 + 16) * 4
    prefix = rate_of(bits, height=720, width=1280, frames=1, scales=range(2))
    assert prefix.nominal_bits == (1 + 4) * 4
    assert full.raw_bytes == 11


def test_mean_metrics_skips_missing() -> None:
    rows = [
        {"lpips": 0.1, "dists": None, "psnr": 30.0, "t_lpips": 0.2},
        {"lpips": 0.3, "dists": None, "psnr": 32.0, "t_lpips": 0.4},
    ]
    out = mean_metrics(rows)
    assert out["lpips"] == pytest.approx(0.2)
    assert out["dists"] is None
    assert out["psnr"] == pytest.approx(31.0)
