"""T3 loop: one CPU step + bits-only eval on the tiny 3D model."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from wavear.tok_train import (
    TrainConfig,
    eval_clip,
    load_window,
    train_step,
    window_indices,
)

from tok_tiny import TINY_SCHEDULE, tiny_pair


def test_lr_schedule_and_milestones() -> None:
    cfg = TrainConfig(steps=100, warmup=10, lr=1e-3, lr_min=1e-5)
    assert cfg.lr_at(0) == pytest.approx(1e-4)
    assert cfg.lr_at(9) == pytest.approx(1e-3)
    assert cfg.lr_at(99) < 2e-5
    assert cfg.lr_at(100) == pytest.approx(1e-5, rel=1e-6)
    assert cfg.milestones() == (25, 50, 100)
    with pytest.raises(ValueError):
        TrainConfig(batch=2)


def test_window_indices() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        start, offset = window_indices(81, 8, 2, rng)
        assert start + offset + 8 <= 81
        assert 0 <= offset <= 2


def test_train_step_moves_parameters() -> None:
    _, vae, _ = tiny_pair(trainable=True)
    frames = torch.randn(1, 3, 4, 16, 16)
    cfg = TrainConfig(steps=2, window=3, ctx=1, amp="fp32", rec=1.0, temporal_l1=0.5)
    optimizer = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-3)
    before = {name: p.detach().clone() for name, p in vae.named_parameters()}
    stats = train_step(vae, frames, TINY_SCHEDULE, cfg, optimizer)
    assert torch.isfinite(torch.tensor(stats["total"]))
    assert stats["frames"] == 4.0
    assert stats["nominal_bits_per_frame"] == 21 * 8
    assert "temporal_l1" in stats
    changed = [name for name, p in vae.named_parameters() if not torch.equal(p, before[name])]
    assert changed, "no parameter changed"
    # a second step must not reuse a freed graph
    stats2 = train_step(vae, frames, TINY_SCHEDULE, cfg, optimizer)
    assert math.isfinite(stats2["total"])


def test_eval_clip_decodes_from_bits() -> None:
    _, vae, _ = tiny_pair(trainable=False)
    frames = torch.randn(1, 3, 3, 16, 16)
    out = eval_clip(vae, frames, TINY_SCHEDULE, i_period=3)
    assert out["psnr"] is not None
    assert out["lpips"] is None and out["dists"] is None and out["t_lpips"] is None
    assert out["nominal_bits"] == 3 * 21 * 8
    assert out["pixels"] == 16 * 16 * 3


def test_load_window_requires_new_data_api() -> None:
    # data.load_window is only exercised on the cluster (needs ffmpeg + clips);
    # here we only check the pure index helper and that the import signature is
    # the one the training loop calls.
    import inspect

    sig = inspect.signature(load_window)
    assert "total_frames" in sig.parameters
    assert "ctx" in sig.parameters


def test_train_step_with_dists_term() -> None:
    _, vae, _ = tiny_pair(trainable=True)
    frames = torch.randn(1, 3, 4, 16, 16)
    cfg = TrainConfig(steps=2, window=3, ctx=1, amp="fp32", rec=1.0, dists=0.1)
    optimizer = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-3)
    dummy = lambda a, b: (a - b).abs().mean()
    stats = train_step(vae, frames, TINY_SCHEDULE, cfg, optimizer, dists=dummy)
    assert "dists" in stats
    assert math.isfinite(stats["total"])
    assert stats["total"] >= 0.1 * stats["dists"] - 1e-6
