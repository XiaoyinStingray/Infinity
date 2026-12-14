"""T3.5 decoder-only repair: freeze contract, variants, T=1 invariance."""

from __future__ import annotations

import pytest
import torch

from wavear.tok_t35 import (
    T35Config,
    freeze_decoder_past_only,
    frozen_teacher,
    single_frame_rec,
    t35_step,
    variant_codes,
)
from wavear.tok_vae import decode, encode_clip, sum_codes_from_cells

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_pair


def _vae():
    _vae2d, vae3d, _ = tiny_pair(trainable=False)
    return vae3d


def _decoder_conv_weights(vae):
    import torch.nn as nn

    return [
        (name, m)
        for name, m in vae.decoder.named_modules()
        if isinstance(m, nn.Conv3d) and m.weight.shape[2] >= 2
    ]


def test_freeze_keeps_current_slice_and_norms_bit_identical() -> None:
    vae = _vae()
    before = {name: m.weight.detach().clone() for name, m in _decoder_conv_weights(vae)}
    other_before = {
        name: p.detach().clone()
        for name, p in vae.decoder.named_parameters()
        if not name.endswith(".weight") or name.split(".")[-2] not in {n.split(".")[-2] for n, _ in _decoder_conv_weights(vae)}
    }
    report = freeze_decoder_past_only(vae.decoder)
    assert report["convs"] == len(before) and report["trainable_params"] > 0

    teacher = frozen_teacher(vae)
    cfg = T35Config(steps=2, window=3, amp="fp32", perc=0.0, lambda_teacher=0.0,
                    lambda_static=1.0, lambda_prev=0.5, w_real=0.5)
    frames = rand_frames(1, 3, 16)
    opt = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    stats = t35_step(vae, teacher, frames, TINY_SCHEDULE, cfg, opt)
    assert torch.isfinite(torch.tensor(stats["total"]))

    for name, conv in _decoder_conv_weights(vae):
        assert torch.equal(conv.weight.detach()[..., -1, :, :], before[name][..., -1, :, :]), name
        # some past slice must have moved (otherwise the repair does nothing)
    moved = any(
        not torch.equal(conv.weight.detach()[..., :-1, :, :], before[name][..., :-1, :, :])
        for name, conv in _decoder_conv_weights(vae)
    )
    assert moved
    for name, value in other_before.items():
        assert torch.equal(dict(vae.decoder.named_parameters())[name].detach(), value), name


def test_t1_decode_is_bit_identical_after_a_step() -> None:
    vae = _vae()
    teacher = frozen_teacher(vae)
    frames = rand_frames(1, 2, 16)
    with torch.no_grad():
        codes, _ = encode_clip(vae, frames, TINY_SCHEDULE, temporal=True)
        rec_before = single_frame_rec(vae, codes, 0).clone()

    freeze_decoder_past_only(vae.decoder)
    cfg = T35Config(steps=2, window=2, amp="fp32", perc=0.0, lambda_teacher=0.0)
    opt = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    t35_step(vae, teacher, frames, TINY_SCHEDULE, cfg, opt)

    with torch.no_grad():
        rec_after = single_frame_rec(vae, codes, 0)
    assert torch.equal(rec_after, rec_before)


def test_variants_static_repeats_and_prev_shifts() -> None:
    vae = _vae()
    frames = rand_frames(1, 4, 16)
    with torch.no_grad():
        codes, _ = encode_clip(vae, frames, TINY_SCHEDULE, temporal=True)
    static = variant_codes(codes, "static")
    prev = variant_codes(codes, "prev")
    real = variant_codes(codes, "real")
    for (k, t), value in static.q_by_cell.items():
        assert value is codes.q_by_cell[(k, 0)]
    for (k, t), value in prev.q_by_cell.items():
        assert value is codes.q_by_cell[(k, max(t - 1, 0))]
    assert real is codes
    # with >= 3 frames the two variants are genuinely different
    assert not torch.equal(static.q_by_cell[(0, 2)], prev.q_by_cell[(0, 2)])
    with pytest.raises(ValueError):
        variant_codes(codes, "bogus")


def test_teacher_is_frozen_and_distinct() -> None:
    vae = _vae()
    teacher = frozen_teacher(vae)
    assert teacher is not vae
    assert all(not p.requires_grad for p in teacher.parameters())
    assert teacher.training is False


def test_config_guards() -> None:
    with pytest.raises(ValueError):
        T35Config(window=1)
    with pytest.raises(ValueError):
        T35Config(w_real=0.0)
    with pytest.raises(ValueError):
        T35Config(amp="fp16")
    cfg = T35Config(steps=600)
    assert cfg.milestones() == (250, 500, 600)


def test_step_requires_lpips_unless_disabled() -> None:
    vae = _vae()
    teacher = frozen_teacher(vae)
    freeze_decoder_past_only(vae.decoder)
    cfg = T35Config(steps=1, window=2, amp="fp32", perc=0.1)
    opt = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-4)
    with pytest.raises(ValueError):
        t35_step(vae, teacher, rand_frames(1, 2, 16), TINY_SCHEDULE, cfg, opt, perceptual=None)


class _ShapeCheckedPerceptual:
    """Stands in for LPIPS on CPU: asserts the two operands line up."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, a, b):
        assert a.shape == b.shape, f"{tuple(a.shape)} vs {tuple(b.shape)}"
        self.calls.append(tuple(a.shape))
        return (a - b).abs().mean()

    def temporal(self, gt, rec):
        d_gt = (gt[:, :, 1:] - gt[:, :, :-1]) / 2
        d_rec = (rec[:, :, 1:] - rec[:, :, :-1]) / 2
        assert d_gt.shape == d_rec.shape
        self.calls.append(tuple(d_gt.shape))
        return (d_gt - d_rec).abs().mean()


def test_step_with_perceptual_matches_variant_targets() -> None:
    """static/prev targets must have exactly the shape of the rec slice."""
    vae = _vae()
    teacher = frozen_teacher(vae)
    freeze_decoder_past_only(vae.decoder)
    frames = rand_frames(1, 4, 16)
    cfg = T35Config(
        steps=2, window=4, amp="fp32", perc=0.1, lambda_teacher=0.75,
        lambda_static=1.0, lambda_prev=0.5,
    )
    opt = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-4)
    fake = _ShapeCheckedPerceptual()
    stats = t35_step(vae, teacher, frames, TINY_SCHEDULE, cfg, opt, perceptual=fake)
    for key in ("real/lpips", "real/teacher", "static/lpips", "prev/lpips"):
        assert key in stats and torch.isfinite(torch.tensor(stats[key])), key
    # real = W frames, static/prev = W-1 frames
    assert (1, 3, 4, 16, 16) in fake.calls
    assert (1, 3, 3, 16, 16) in fake.calls


def test_static_gate_shapes_with_fake_perceptual() -> None:
    """The in-training gate must run on (1,3,T,H,W) and keep every pair aligned."""
    from wavear.tok_t35 import static_gate

    vae = _vae()
    frames = rand_frames(1, 5, 16)
    fake = _ShapeCheckedPerceptual()
    gate = static_gate(vae, frames, TINY_SCHEDULE, perceptual=fake)
    assert set(gate) == {
        "to_frame0_mean",
        "to_frame0_max",
        "to_prev_mean",
        "copy_lpips",
        "copy_psnr",
        "copy_t_lpips",
    }
    # at init the inflated past slices are exactly zero, so repeated codes give
    # a constant output: the drift the gate measures appears only after training
    assert gate["to_frame0_mean"] <= 1e-6
    assert gate["to_prev_mean"] <= 1e-6
    # three shapes are legal: full clip (5), temporal delta (4), pair (1)
    seen = {shape[2] for shape in fake.calls}
    assert seen <= {1, 4, 5}, seen
    assert 1 in seen and 4 in seen


# ----------------------------------------------------------------------
# temporal-kernel DC renormalisation (zero-training candidate)
# ----------------------------------------------------------------------
def _load_renorm():
    import importlib.util
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "tok_kernel_renorm", root / "tools" / "tok_kernel_renorm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_renorm_makes_past_taps_zero_sum_and_keeps_t1() -> None:
    mod = _load_renorm()
    vae = _vae()
    frames = rand_frames(1, 2, 16)
    with torch.no_grad():
        codes, _ = encode_clip(vae, frames, TINY_SCHEDULE, temporal=True)
        rec_before = single_frame_rec(vae, codes, 0).clone()

    cur_before = {}
    for name, conv in vae.decoder.named_modules():
        if isinstance(conv, torch.nn.Conv3d) and conv.weight.shape[2] >= 2:
            cur_before[name] = conv.weight.detach()[..., -1, :, :].clone()

    touched = mod.project(vae.decoder, 1.0)
    assert touched == len(cur_before)
    for name, conv in vae.decoder.named_modules():
        if not isinstance(conv, torch.nn.Conv3d) or conv.weight.shape[2] < 2:
            continue
        past_sum = conv.weight.detach()[..., :-1, :, :].sum(dim=2)
        assert past_sum.abs().max().item() < 1e-7, name
        assert torch.equal(conv.weight.detach()[..., -1, :, :], cur_before[name]), name

    with torch.no_grad():
        rec_after = single_frame_rec(vae, codes, 0)
    assert torch.equal(rec_after, rec_before)


def test_renorm_alpha_zero_is_a_noop() -> None:
    mod = _load_renorm()
    vae = _vae()
    before = {
        name: conv.weight.detach().clone()
        for name, conv in vae.decoder.named_modules()
        if isinstance(conv, torch.nn.Conv3d)
    }
    mod.project(vae.decoder, 0.0)
    for name, conv in vae.decoder.named_modules():
        if isinstance(conv, torch.nn.Conv3d):
            assert torch.equal(conv.weight.detach(), before[name]), name
