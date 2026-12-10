"""Shared tokenizer eval: YUV name parsing, paired 2D/3D, deltas."""

from __future__ import annotations

import pytest
import torch

from wavear.data import parse_yuv_name
from wavear.tok_eval import delta_metrics, paired_eval

from tok_tiny import TINY_SCHEDULE, tiny_pair


def test_parse_yuv_name() -> None:
    info = parse_yuv_name("Beauty_1920x1080_120fps_420_8bit_YUV.yuv")
    assert info == {"width": 1920, "height": 1080, "fps": 120.0}
    info = parse_yuv_name("BQTerrace_1920x1080_60fps.yuv")
    assert info == {"width": 1920, "height": 1080, "fps": 60.0}
    info = parse_yuv_name("RaceHorses_832x480_30fps.yuv")
    assert info == {"width": 832, "height": 480, "fps": 30.0}
    with pytest.raises(ValueError):
        parse_yuv_name("clip.yuv")


def test_paired_eval_tiny() -> None:
    vae2d, vae3d, _ = tiny_pair()
    frames = torch.randn(1, 3, 2, 16, 16)
    m2, m3 = paired_eval(vae2d, vae3d, frames, TINY_SCHEDULE)
    assert m2.psnr is not None
    assert m3["psnr"] is not None
    assert m2.lpips is None and m3["lpips"] is None
    assert set(m3) == {"lpips", "dists", "psnr", "t_lpips"}


def test_delta_metrics_skips_none() -> None:
    d = delta_metrics(
        {"lpips": 0.1, "dists": None, "psnr": 30.0, "t_lpips": 0.2},
        {"lpips": 0.3, "dists": 0.1, "psnr": 32.0, "t_lpips": 0.4},
    )
    assert d["lpips"] == pytest.approx(0.2)
    assert d["dists"] is None
    assert d["psnr"] == pytest.approx(2.0)
