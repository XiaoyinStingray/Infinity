"""Tests for the Infinity glue that can run without the real model.

``forward_window`` needs CUDA + flex_attention + weights, so it is exercised on
G121 (see ``wavear/g121_check.py``).  What is testable here is everything that
silently produces a wrong number: the per-frame extras (I frames must not get
E_time/E_type), the per-cell reference *scale range* (refs use ``k' <= k`` while
the own-frame state uses ``k' < k``), and the self-check assertions.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from wavear.grid import Grid, Scale
from wavear.infinity_trunk import TemporalInfinity
from wavear.ip import IPPlan
from wavear.layout import VideoLayout
from wavear.slots import Slot
from wavear.temporal import RefKV
from wavear.token import ClipCodes, scale_schedule


class FakeModel(nn.Module):
    """Just enough of Infinity's attribute surface for the glue."""

    def __init__(self, dim: int = 8, heads: int = 2, depth: int = 4) -> None:
        super().__init__()
        self.C = dim
        self.num_heads = heads
        self.d_vae = 4
        self.norm0_ve = nn.Identity()
        self.word_embed = nn.Linear(4, dim)
        self.lvl_embed = nn.Embedding(15, dim)
        self.unregistered_blocks = nn.ModuleList([nn.Identity() for _ in range(depth)])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}
        self.text_maxlen = 4
        self.cfg_uncond = nn.Parameter(torch.zeros(4, 8))


def tiny_grid(frames: int = 3, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def make(frames: int = 3, scales: int = 3, depth: int = 4, dim: int = 8):
    grid = tiny_grid(frames, scales)
    plan = IPPlan(frames=frames, num_scales=scales, k_tx=1, i_period=frames)
    model = FakeModel(dim=dim, depth=depth)
    schedule = scale_schedule(grid)
    half = dim // 2
    model.rope2d_freqs_grid[
        str(tuple((1, h, w) for _, h, w in schedule))
    ] = torch.zeros(2, 1, 1, 1, grid.tokens_per_frame, half)
    return model, grid, plan, TemporalInfinity(model, grid=grid, plan=plan)


def test_adapter_layers_every_four_blocks() -> None:
    model, grid, plan, temporal = make(depth=8)
    assert temporal.adapter_layers == (3, 7)
    assert len(temporal.adapters) == 2
    with pytest.raises(ValueError):
        TemporalInfinity(FakeModel(depth=2), grid=grid, plan=plan, adapter_layers=())


def test_lvl_extra_is_i_frame_clean() -> None:
    model, grid, plan, temporal = make()
    dtype, device = torch.float32, torch.device("cpu")
    for t in range(3):
        extra = temporal.lvl_extra(1, t, 2, dtype, device)
        assert extra.shape == (2, 1, model.C)
        base = model.lvl_embed.weight[1].expand(2, 1, model.C)
        if plan.is_i(t):
            assert torch.equal(extra, base), "I frames must not get E_time / E_type"
        else:
            # zero-initialised: still equal to lvl_embed until training moves them
            assert torch.equal(extra, base)
    with torch.no_grad():
        temporal.e_type.fill_(1.0)
    p = temporal.lvl_extra(1, 2, 1, dtype, device)
    i = temporal.lvl_extra(1, 0, 1, dtype, device)
    assert not torch.equal(p, i), "E_type must show up on the P frame only"


def test_cell_inputs_use_the_right_scale_ranges() -> None:
    model, grid, plan, temporal = make(frames=3, scales=3)
    schedule = scale_schedule(grid)
    codes = ClipCodes(
        q_by_cell={
            (k, t): torch.zeros(1, 4, grid.scale(k).height, grid.scale(k).width)
            for t in range(3)
            for k in range(3)
        },
        bits_by_cell={
            (k, t): torch.zeros(1, grid.cell_tokens(k), 4)
            for t in range(3)
            for k in range(3)
        },
        scale_schedule=schedule,
    )
    layout = VideoLayout.build(grid, plan)
    inputs = temporal.cell_inputs(codes, layout, 1, torch.float32, torch.device("cpu"))

    assert inputs[(0, 0)].same is None  # k=0 is the SOS slot
    assert inputs[(0, 0)].short is None  # I frame has no temporal stream
    assert inputs[(0, 0)].long is None
    for k in range(1, 3):
        assert inputs[(k, 0)].same is not None
        assert inputs[(k, 0)].short is None
    for k in range(3):
        cell = (k, 1)  # t = t_I + 1: short == long, so the long stream is dropped
        assert inputs[cell].short is not None
        assert inputs[cell].long is None
        h, w = grid.scale(k).height, grid.scale(k).width
        assert inputs[cell].short.shape == (1, 4, h, w)
        assert inputs[cell].extra.shape == (1, 1, model.C)


def test_self_check_passes_and_registers_rope() -> None:
    model, grid, plan, temporal = make(frames=4)
    info = temporal.self_check()
    assert info["nm0_identity"] is True
    assert info["blocks"] == 4
    assert info["adapter_layers"] == (3,)
    assert info["e_time_rows"] == plan.etime_size
    window = plan.window_at(0, 2)
    key = str(temporal.schedule_key(VideoLayout.build(grid, plan, window)))
    assert key in model.rope2d_freqs_grid


def test_self_check_rejects_cond_drop_and_missing_rope() -> None:
    model, grid, plan, temporal = make()
    model.cond_drop_rate = 0.1
    with pytest.raises(AssertionError):
        temporal.self_check()

    model, grid, plan, temporal = make()
    model.rope2d_freqs_grid.clear()
    with pytest.raises(KeyError):
        temporal.self_check()


def test_null_label_is_2d_and_batched() -> None:
    """ca_kv expects (sum_lens, Ct5) + cu_seqlens, not a 3-D batch."""

    class WithText(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_maxlen = 5
            self.cfg_uncond = nn.Parameter(torch.arange(5 * 8).float().view(5, 8))

    from wavear.infinity_trunk import null_label

    model = WithText()
    kv, lens, cu, total = null_label(model, 2)
    assert kv.shape == (10, 8) and total == 5 and lens == [5, 5]
    assert cu.tolist() == [0, 5, 10]
    assert torch.equal(kv[5:], kv[:5])


def test_embed_moves_channels_to_last() -> None:
    """word_embed/LayerNorm act on the last dim: (B,d,h,w) must be permuted."""
    model, grid, plan, temporal = make()
    x = torch.arange(1 * 4 * 2 * 3, dtype=torch.float32).view(1, 4, 2, 3)
    out = temporal.embed(x)
    assert out.shape == (1, 6, model.C)
    expected = model.word_embed(x.permute(0, 2, 3, 1)).flatten(1, 2)
    assert torch.allclose(out, expected)


def test_head_dim_guard_names_the_fix() -> None:
    """flex_attention needs head_dim in {32,64,128,256}; fail early, not in the kernel."""
    import pytest

    from wavear.infinity_trunk import MODEL_KWARGS, _build_infinity

    assert MODEL_KWARGS["infinity_layer12_po2"]["embed_dim"] // MODEL_KWARGS["infinity_layer12_po2"]["num_heads"] == 128
    assert MODEL_KWARGS["infinity_layer12"]["embed_dim"] // MODEL_KWARGS["infinity_layer12"]["num_heads"] == 96
    with pytest.raises(ValueError, match="head_dim=96"):
        _build_infinity(
            None,
            model_type="infinity_layer12",
            pn="0.06M",
            batch_size=1,
            device="cpu",
            use_flex_attn=True,
            bf16=False,
            train_h_div_w_list=(0.5625,),
            rope2d_normalized_by_hw=2,
        )


# ----------------------------------------------------------------------
# P0: 129-frame single-GOP refs (dt up to 128) must not crash
# ----------------------------------------------------------------------
def test_129f_slots_and_adapter_max_dt() -> None:
    from wavear.slots import ref_slots
    from wavear.temporal import TemporalAdapter

    grid = Grid(scales=(Scale(0, 1, 1), Scale(1, 2, 2)), frames=129)
    plan = IPPlan(frames=129, num_scales=2, k_tx=0)  # single GOP, etime 128
    assert plan.etime_size == 128
    slots = ref_slots(grid, plan, (1, 128), geometry="ben")
    assert max(slot.dt for slot in slots) == 128

    ok = TemporalAdapter(dim=8, num_heads=2, max_dt=128)
    with torch.no_grad():
        ok.gamma.fill_(0.5)
    q = torch.randn(1, 4, 8)
    refs = [
        RefKV(hidden=torch.randn(1, 4, 8), slot=slot) for slot in slots
    ]
    assert ok(q, refs).shape == q.shape

    with pytest.raises(ValueError, match="outside"):
        TemporalAdapter(dim=8, num_heads=2, max_dt=32)(q, refs)


def test_self_check_rejects_a_small_adapter_max_dt() -> None:
    model, grid, plan, temporal = make(frames=4)
    for adapter in temporal.adapters.values():
        adapter.max_dt = 1  # simulate the 33f-only default
    with pytest.raises(AssertionError, match="max_dt"):
        temporal.self_check()


# ----------------------------------------------------------------------
# P1.1: the adapter must actually use per-cell 2D RoPE
# ----------------------------------------------------------------------
def test_frame_rope_rotates_each_cell_with_its_own_positions() -> None:
    from wavear.infinity_trunk import FrameRope

    model, grid, plan, temporal = make(frames=3, scales=3, dim=8)
    head_dim = 8
    # a real RoPE cache is (cos, sin) of angles, so pairs keep their norm
    angles = torch.rand(1, 1, 1, 1, grid.tokens_per_frame, head_dim // 2) * 6.28
    cache = torch.cat([angles.cos(), angles.sin()], dim=0)
    rope = FrameRope(cache, grid)
    for k in range(3):
        assert rope.positions(k).shape[4] == grid.cell_tokens(k)

    q = torch.randn(1, 2, grid.cell_tokens(2), head_dim)
    k1 = torch.randn(1, 2, grid.cell_tokens(1), head_dim)
    k2 = torch.randn(1, 2, grid.cell_tokens(0), head_dim)
    k = torch.cat([k1, k2], dim=2)
    q_rot, k_rot = rope(q, k, (2, 1), [(1, 0), (0, 0)])
    assert not torch.allclose(q_rot, q)
    assert not torch.allclose(k_rot, k)
    # a rotation preserves the norm of each (x, y) pair
    assert torch.allclose(
        q_rot.reshape(*q.shape[:-1], -1, 2).norm(dim=-1),
        q.reshape(*q.shape[:-1], -1, 2).norm(dim=-1),
        atol=1e-5,
    )
    # scale 1 and scale 0 refs get different rope, not the same slice
    assert not torch.allclose(
        k_rot[:, :, : grid.cell_tokens(1)], k_rot[:, :, grid.cell_tokens(1) :]
    )


def test_adapter_rope_changes_the_output() -> None:
    from wavear.temporal import TemporalAdapter

    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)

    def rope_fn(q, k, q_cell, kv_cells):
        return q * 1.7, k * 0.3

    hidden = torch.randn(1, 4, 8)
    refs = [RefKV(hidden=torch.randn(1, 4, 8), slot=Slot(cell=(1, 2), role="short", dk=0, dt=1))]
    without = adapter(hidden, refs)
    with_rope = adapter(hidden, refs, q_cell=(1, 3), rope_fn=rope_fn)
    assert not torch.allclose(without, with_rope)
    with pytest.raises(ValueError, match="q_cell"):
        adapter(hidden, refs, rope_fn=rope_fn)


# ----------------------------------------------------------------------
# P1.2: refs inside the window keep their gradient
# ----------------------------------------------------------------------
def test_window_refs_keep_gradient() -> None:
    from wavear.model import AdapterStep, apply_adapters
    from wavear.temporal import TemporalAdapter

    grid = Grid(scales=(Scale(0, 1, 1), Scale(1, 2, 2)), frames=3)
    plan = IPPlan(frames=3, num_scales=2, k_tx=0)
    layout = VideoLayout.build(grid, plan, frames=(1, 2))
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)
    step = AdapterStep.for_frames(grid, plan, layout, (1, 2))
    # frame 0 is the long ref and lives outside the window -> comes from the cache
    step.cache = {0: {(k, 0): torch.zeros(1, grid.cell_tokens(k), 8) for k in range(2)}}
    h = torch.randn(1, layout.num_tokens, 8, requires_grad=True)
    out = apply_adapters(0, h, step, {0: adapter}, layout)
    out[:, layout.token_slice((0, 2))].sum().backward()
    assert h.grad is not None
    # frame 2's adapter reads frame 1 -> frame 1's tokens must carry gradient
    assert h.grad[:, layout.token_slice((0, 1))].abs().sum() > 0
    assert h.grad[:, layout.token_slice((1, 1))].abs().sum() > 0


def test_target_q_does_not_enter_its_own_input() -> None:
    model, grid, plan, temporal = make(frames=4, scales=3)
    schedule = scale_schedule(grid)
    q = {
        (k, t): torch.zeros(1, 4, grid.scale(k).height, grid.scale(k).width)
        for t in range(4)
        for k in range(3)
    }
    bits = {
        (k, t): torch.zeros(1, grid.cell_tokens(k), 4)
        for t in range(4)
        for k in range(3)
    }
    layout = VideoLayout.build(grid, plan)
    from wavear.token import ClipCodes

    before = temporal.cell_inputs(
        ClipCodes(q_by_cell=dict(q), bits_by_cell=bits, scale_schedule=schedule),
        layout, 1, torch.float32, torch.device("cpu"),
    )
    q[(2, 3)] = torch.full_like(q[(2, 3)], 99.0)  # perturb the target cell itself
    after = temporal.cell_inputs(
        ClipCodes(q_by_cell=dict(q), bits_by_cell=bits, scale_schedule=schedule),
        layout, 1, torch.float32, torch.device("cpu"),
    )
    cell = (2, 3)
    for field in ("same", "short", "long"):
        a, b = getattr(before[cell], field), getattr(after[cell], field)
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b), f"{field} of {cell} depends on its own q"
