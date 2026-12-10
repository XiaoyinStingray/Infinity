"""r03 loss wiring: L_rate weights, L_rec/L_temporal, ramp, param groups, sampling.

Uses the CPU fake trunk from ``test_train.py`` (same loss/slicing code as the
2B path), so these run in CI without CUDA or weights.
"""

from __future__ import annotations

import math

import pytest
import torch

from infinity.models.bsq_vae.multiscale_bsq import BSQ
from wavear.data import ClipSampler
from wavear.train import (
    NEW_PARAM_OWNERS,
    TrainConfig,
    build_param_groups,
    lambda_scale,
    run,
)

from tests.test_train import make_case


def make_quantizer(d_bits: int = 4) -> BSQ:
    return BSQ(dim=d_bits, codebook_size=2**d_bits, codebook_scale=1 / math.sqrt(d_bits))


def test_lambda_ramp_hits_target_at_the_end() -> None:
    assert lambda_scale(0, 0) == 1.0
    assert lambda_scale(0, 100) == pytest.approx(0.01)
    assert lambda_scale(49, 100) == pytest.approx(0.5)
    assert lambda_scale(99, 100) == 1.0
    assert lambda_scale(500, 100) == 1.0


def test_distortion_terms_enter_the_total_and_the_metrics(tmp_path) -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    cfg = TrainConfig(
        steps=2, window=2, lr=1e-2, k_tx_choices=(1,), log_every=1,
        suffix_weight=0.25, lambda_rec=0.5, lambda_temporal=0.025,
    )
    history = run(
        trunk, codes, text, plan, grid, cfg, str(tmp_path),
        height=64, width=64, quantizer=make_quantizer(4),
    )
    for metrics in history:
        assert metrics["loss"] == metrics["loss"]
        for key in ("loss_rec", "loss_temporal", "loss_rate", "bit_acc_suffix"):
            assert key in metrics, key
        assert metrics["lambda_rec"] == 0.5
        # per-scale keys exist for every scale present in the window
        assert any(k.startswith("acc_k") for k in metrics)


def test_suffix_weight_changes_l_rate_only(tmp_path) -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    torch.manual_seed(0)
    common = dict(steps=1, window=2, lr=0.0, k_tx_choices=(1,), log_every=1)

    def loss_rate(suffix_weight: float) -> float:
        cfg = TrainConfig(suffix_weight=suffix_weight, **common)
        history = run(
            trunk, codes, text, plan, grid, cfg, str(tmp_path / str(suffix_weight)),
            height=64, width=64,
        )
        return history[0]["loss_rate"]

    heavy = loss_rate(1.0)
    light = loss_rate(0.05)
    assert heavy != light
    # down-weighting the suffix pulls L_rate towards the transmitted-cell CE,
    # i.e. it moves (the direction is data dependent, so only assert movement)


def test_start_step_resumes_the_schedule(tmp_path) -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    cfg = TrainConfig(steps=4, window=2, lr=1e-2, k_tx_choices=(1,), log_every=1)
    history = run(
        trunk, codes, text, plan, grid, cfg, str(tmp_path),
        height=64, width=64, start_step=2,
    )
    assert [m["step"] for m in history] == [2, 3]


class _TinyModule(torch.nn.Module):
    """Just enough structure for build_param_groups."""

    def __init__(self) -> None:
        super().__init__()
        self.adapters = torch.nn.ModuleDict({"0": torch.nn.Linear(4, 4)})
        self.lora = torch.nn.ModuleDict({"b0_qkv": torch.nn.Linear(4, 4)})
        self.input_adapter = torch.nn.Linear(4, 4)
        self.p_head = torch.nn.Linear(4, 4)
        self.e_type = torch.nn.Parameter(torch.zeros(1, 1, 4))


def test_param_groups_use_layered_learning_rates() -> None:
    module = _TinyModule()
    cfg = TrainConfig(lr=5e-4, lr_input=1e-3, lr_lora=2e-4)
    groups = build_param_groups(module, cfg)
    by_lr = {group["lr"]: len(group["params"]) for group in groups}
    # input_adapter (2 params) + p_head (2) @ 1e-3; adapters (2) + e_type (1) @ 5e-4;
    # lora pack (2) @ 2e-4
    assert by_lr == {1e-3: 4, 5e-4: 3, 2e-4: 2}, by_lr
    total = sum(len(group["params"]) for group in groups)
    assert total == len(list(module.parameters()))


def test_param_groups_fall_back_to_lr() -> None:
    module = _TinyModule()
    groups = build_param_groups(module, TrainConfig(lr=3e-3))
    assert [g["lr"] for g in groups] == [3e-3]
    assert sum(len(g["params"]) for g in groups) == len(list(module.parameters()))


def test_clip_sampler_without_replacement_covers_the_split_once() -> None:
    split = {"train": [f"c{i}" for i in range(10)], "clip_frames": 81}
    sampler = ClipSampler(split, "train", frames=33, seed=1, replace=False)
    seen = [sampler.sample()[0] for _ in range(10)]
    assert sorted(seen) == sorted(split["train"]), "one epoch must cover every clip once"
    assert sampler.epochs == 1
    sampler.sample()
    assert sampler.epochs == 2


def test_clip_sampler_with_replacement_may_repeat() -> None:
    split = {"train": [f"c{i}" for i in range(3)], "clip_frames": 81}
    sampler = ClipSampler(split, "train", frames=33, seed=0)
    assert len({sampler.sample()[0] for _ in range(30)}) <= 3


def test_new_param_owners_include_the_r03_modules() -> None:
    for name in ("input_adapter", "p_head", "lora"):
        assert name in NEW_PARAM_OWNERS


def test_clip_sampler_skip_continues_the_epoch() -> None:
    split = {"train": [f"c{i}" for i in range(6)], "clip_frames": 81}
    fresh = ClipSampler(split, "train", frames=33, seed=3, replace=False)
    walked = [fresh.sample()[0] for _ in range(2)]

    resumed = ClipSampler(split, "train", frames=33, seed=3, replace=False)
    resumed.skip(2)
    assert [resumed.sample()[0] for _ in range(2)] == [
        fresh.sample()[0] for _ in range(2)
    ], "skip(n) must reproduce the stream state after n samples"
    assert walked  # the first two are consumed


def test_lambda_calibration_at_step_zero(tmp_path) -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    cfg = TrainConfig(
        steps=2, window=2, lr=1e-2, k_tx_choices=(1,), log_every=1,
        suffix_weight=0.25, lambda_rec=0.5, lambda_temporal=0.025,
        lambda_calibrate=True,
    )
    history = run(
        trunk, codes, text, plan, grid, cfg, str(tmp_path),
        height=64, width=64, quantizer=make_quantizer(4),
    )
    first = history[0]
    assert 0.1 <= first["lambda_rec"] <= 2.0, first["lambda_rec"]
    assert abs(first["lambda_temporal"] - 0.05 * first["lambda_rec"]) < 1e-9
    # later steps keep the calibrated value (not re-calibrated every step)
    assert history[1]["lambda_rec"] == first["lambda_rec"]
