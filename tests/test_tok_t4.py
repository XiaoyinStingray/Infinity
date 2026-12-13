"""T4 MRTC training loop: wiring, freezing, and the target-only window step."""

from __future__ import annotations

import pytest
import torch

from wavear.grid import Grid, Scale
from wavear.mrtc import gop_plan
from wavear.tok_t4 import (
    T4Config,
    detach_frames,
    merge_codes,
    shift_codes,
    t4_step,
)
from wavear.tok_vae import encode_clip, encode_latents, quantize_latents

from tok_tiny import TINY_SCHEDULE, rand_frames, tiny_pair


def tiny_grid(frames: int = 4) -> Grid:
    return Grid(
        scales=(Scale(0, 1, 1), Scale(1, 2, 2), Scale(2, 4, 4)), frames=frames
    )


class _Layout:
    """Minimum of ``VideoLayout`` that ``temporal_infinity_frame`` slices."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self._offsets = {}
        start = 0
        for k in range(grid.num_scales):
            count = grid.cell_tokens(k)
            self._offsets[k] = (start, count)
            start += count

    def token_slice(self, cell) -> slice:
        start, count = self._offsets[cell[0]]
        return slice(start, start + count)


class ToyAR:
    """Same interface as ``TemporalInfinity``; logits are linear in ``q``."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.seen_cache_frames: list[tuple[int, ...]] = []

    def build_prefix_cache(self, codes, text, frames):
        self.seen_cache_frames.append(tuple(frames))
        return {"frames": tuple(frames)}

    def forward_window(self, codes, text, *, frames=None, cache=None):
        if frames is None or len(frames) != 1:
            raise ValueError("ToyAR scores exactly one target frame")
        t = frames[0]
        pieces = [
            codes.q_by_cell[(k, t)].flatten(2).transpose(1, 2)
            for k in range(self.grid.num_scales)
        ]
        x = torch.cat(pieces, dim=1)
        logits = torch.cat([-x, x], dim=-1)
        return logits, None, _Layout(self.grid)


def _unfrozen_vae():
    _vae2d, vae3d, _ = tiny_pair(trainable=False)
    vae3d.requires_grad_(False)
    vae3d.encoder.requires_grad_(True)
    return vae3d


def _optimizer(vae):
    return torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=1e-4)


def test_shift_merge_detach_roundtrip() -> None:
    vae = _unfrozen_vae()
    frames = rand_frames(1, 2, 16)
    codes, _ = encode_clip(vae, frames, TINY_SCHEDULE, temporal=True)
    shifted = shift_codes(codes, 5)
    assert {t for _, t in shifted.q_by_cell} == {5, 6}
    assert shifted.q_by_cell[(0, 5)] is codes.q_by_cell[(0, 0)]
    merged = merge_codes(shifted, shift_codes(codes, 9))
    assert {t for _, t in merged.q_by_cell} == {5, 6, 9, 10}
    kept = detach_frames(merged, keep=(6,))
    assert kept.q_by_cell[(0, 6)].requires_grad == merged.q_by_cell[(0, 6)].requires_grad
    assert not kept.q_by_cell[(0, 5)].requires_grad


def test_t4_step_updates_encoder_only() -> None:
    vae = _unfrozen_vae()
    opt = _optimizer(vae)
    before = {name: p.detach().clone() for name, p in vae.encoder.named_parameters()}
    decoder_before = {
        name: p.detach().clone() for name, p in vae.decoder.named_parameters()
    }

    grid = tiny_grid(4)
    plan = gop_plan(grid, k_tx=1, i_period=4)
    ar = ToyAR(grid)
    cfg = T4Config(
        steps=2,
        ctx=2,
        amp="fp32",
        perc=0.0,
        temporal_perc=0.0,
        temporal_l1=0.5,
        lambda_star=0.1,
        i_period=4,
    )
    frames_win = rand_frames(1, 3, 16)

    stats = t4_step(
        vae,
        ar,
        text=None,
        frames_win=frames_win,
        schedule=TINY_SCHEDULE,
        plan=plan,
        target=3,
        cfg=cfg,
        optimizer=opt,
        frame_offset=1,
    )
    assert torch.isfinite(torch.tensor(stats["total"]))
    assert stats["rate_bits"] > 0.0
    assert stats["k_tx"] == 1.0
    assert stats["window"] == 3.0
    assert stats["lambda_denominator_tokens"] == float(plan.target_tx_tokens(3))
    assert stats["suffix_tokens"] > 0.0
    # offset (1) <= ctx (2): the window still holds the GOP's I, so the cache
    # runs from frame 0 and the true plan is kept
    assert ar.seen_cache_frames == [(0, 1, 2)]
    assert ar.plan.i_period == 4
    # only the encoder moved; the frozen decoder is bit-identical
    for name, p in vae.encoder.named_parameters():
        assert not torch.equal(p.detach(), before[name]), name
    for name, p in vae.decoder.named_parameters():
        assert torch.equal(p.detach(), decoder_before[name]), name


def test_t4_step_rejects_misaligned_window() -> None:
    vae = _unfrozen_vae()
    grid = tiny_grid(4)
    plan = gop_plan(grid, k_tx=1, i_period=4)
    cfg = T4Config(steps=1, ctx=2, amp="fp32", perc=0.0, temporal_perc=0.0, i_period=4)
    with pytest.raises(ValueError):
        t4_step(
            vae,
            ToyAR(grid),
            text=None,
            frames_win=rand_frames(1, 3, 16),
            schedule=TINY_SCHEDULE,
            plan=plan,
            target=3,
            cfg=cfg,
            optimizer=_optimizer(vae),
            frame_offset=0,
        )


def test_t4_step_rejects_i_target() -> None:
    vae = _unfrozen_vae()
    grid = tiny_grid(4)
    plan = gop_plan(grid, k_tx=1, i_period=4)
    cfg = T4Config(steps=1, ctx=2, amp="fp32", perc=0.0, temporal_perc=0.0, i_period=4)
    with pytest.raises(ValueError):
        t4_step(
            vae,
            ToyAR(grid),
            text=None,
            frames_win=rand_frames(1, 3, 16),
            schedule=TINY_SCHEDULE,
            plan=plan,
            target=0,
            cfg=cfg,
            optimizer=_optimizer(vae),
        )


def test_config_guards() -> None:
    with pytest.raises(ValueError):
        T4Config(ctx=0)
    with pytest.raises(ValueError):
        T4Config(temporal_pairs="nope")
    with pytest.raises(ValueError):
        T4Config(lambda_star=-1.0)
    cfg = T4Config(steps=8)
    assert cfg.window == cfg.ctx + 1
    assert cfg.milestones() == (2, 4, 8)


# ----------------------------------------------------------------------
# build_temporal wiring (the two Gate-0 crashes, regression-tested on CPU)
# ----------------------------------------------------------------------
class _FakeVae(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Linear(1, 1)
        self.decoder = torch.nn.Linear(1, 1)


class _FakeTemporal(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.moved_to: list[torch.device] = []
        self.model = torch.nn.Linear(1, 1)

    def to(self, device):  # noqa: D102 - record only
        self.moved_to.append(torch.device(device))
        return self


def test_build_temporal_moves_wrapper_to_vae_device(monkeypatch, tmp_path) -> None:
    import wavear.tok_t4 as t4

    vae = _FakeVae()
    args_path = tmp_path / "model_args.json"
    args_path.write_text(
        '{"model_path": "unused", "model_type": "infinity_layer12_po2",'
        ' "pn": "1M", "bf16": 1, "vae_type": 32}',
        encoding="utf-8",
    )
    monkeypatch.setattr(t4, "build_random_infinity", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(t4, "TemporalInfinity", _FakeTemporal)
    monkeypatch.setattr(
        t4, "load_new_parameters", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    temporal = t4.build_temporal(
        vae, str(args_path), None, grid=tiny_grid(4), i_period=4,
        random_init=True, encoder_trainable=True,
    )
    device = next(vae.parameters()).device
    assert temporal.moved_to and temporal.moved_to[0] == device
    assert vae.encoder.weight.requires_grad
    assert not vae.decoder.weight.requires_grad


def test_build_temporal_random_init_ignores_the_ckpt_path(monkeypatch, tmp_path) -> None:
    import wavear.tok_t4 as t4

    vae = _FakeVae()
    args_path = tmp_path / "model_args.json"
    args_path.write_text(
        '{"model_path": "unused", "model_type": "infinity_layer12_po2",'
        ' "pn": "1M", "bf16": 1, "vae_type": 32}',
        encoding="utf-8",
    )
    monkeypatch.setattr(t4, "build_random_infinity", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(t4, "TemporalInfinity", _FakeTemporal)
    called = {"load": 0}

    def _boom(*a, **k):
        called["load"] += 1
        raise FileNotFoundError("/gdata1/.../ar/v1_720p_r03/r01/ckpt_step1000.pth")

    monkeypatch.setattr(t4, "load_new_parameters", _boom)
    temporal = t4.build_temporal(
        vae,
        str(args_path),
        "/gdata1/.../ar/v1_720p_r03/r01/ckpt_step1000.pth",
        grid=tiny_grid(4),
        i_period=4,
        random_init=True,
    )
    assert called["load"] == 0
    assert temporal.ar_report == {"random_init": True}


def test_copy_codes_are_frame0_everywhere() -> None:
    """AR ask r04 (a)/(b): duplicated-code decode is a valid code set."""
    import importlib.util
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "tok_ask_r04", root / "tools" / "tok_ask_r04.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    from wavear.tok_vae import decode, encode_clip_gop, sum_codes_from_cells

    vae = _unfrozen_vae()
    vae.requires_grad_(False)
    frames = rand_frames(1, 4, 16)
    codes, _ = encode_clip_gop(
        vae, frames, TINY_SCHEDULE, temporal=True, i_period=4
    )
    copied = mod.copy_codes(codes, 4)
    assert {t for _, t in copied.q_by_cell} == {0, 1, 2, 3}
    for cell, q in copied.q_by_cell.items():
        assert q is codes.q_by_cell[(cell[0], 0)]
    with torch.no_grad():
        rec = decode(vae, sum_codes_from_cells(copied), temporal=True)
    assert rec.shape == frames.shape
    assert torch.isfinite(rec).all()
