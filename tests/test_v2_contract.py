"""Contract tests for the v2 temporal AR (PLAN §2–§4, DESIGN_REPLY D1–D7).

These are pure-CPU tests: they must pass on a laptop without CUDA.  They pin
the parts the model / encoder / decoder all depend on:

* I/P schedule, ``k_tx`` and the transmission set,
* training-window sampling and ``E_time`` coverage,
* A2 / BEN reference slots (dedup + boundary rules),
* frame-local, scale-causal attention,
* the 16:9 (1280x720) scale ladder.
"""

from __future__ import annotations

import pytest
import torch

from wavear.context import assert_frame_local, same_frame_context
from wavear.grid import Grid, Scale
from wavear.ip import IPPlan, plan_for_grid, summarize
from wavear.mask import TokenLayout, cell_adjacency, token_mask
from wavear.resolution import (
    H_DIV_W_169,
    LADDER_169,
    LATENT_HW_169,
    is_registered,
    latent_hw,
    register_169,
    resolve_ratio,
    scales_for,
)
from wavear.slots import ROLES, a2_slots, ben_slots, kv_tokens, kv_tokens_by_role


def tiny_grid(frames: int = 4, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


# ----------------------------------------------------------------------
# I/P schedule
# ----------------------------------------------------------------------
def test_i_positions_and_roles() -> None:
    plan = IPPlan(frames=33, num_scales=3, k_tx=1)
    i_frames = [t for t in range(plan.frames) if plan.is_i(t)]
    assert i_frames == [0]  # D8: first frame I, the rest P
    assert plan.dt_i(0) == 0
    assert plan.dt_i(1) == 1
    assert plan.dt_i(32) == 32
    assert plan.short_ref(1) == 0
    assert plan.long_ref(32) == 0
    assert plan.long_ref(0) is None  # I frame has no long ref
    assert plan.p_per_gop == 32
    assert plan.etime_size == 32


def test_periodic_i_frames_are_opt_in() -> None:
    plan = IPPlan(frames=129, num_scales=2, k_tx=0, i_period=32)
    assert plan.i_frames() == (0, 32, 64, 96, 128)
    assert plan.dt_i(31) == 31
    assert plan.etime_size == 31


def test_tx_set_follows_k_tx() -> None:
    plan = IPPlan(frames=4, num_scales=5, k_tx=2)
    assert plan.tx_scales(0) == (0, 1, 2, 3, 4)  # I frame: everything
    assert plan.tx_scales(1) == (0, 1)  # P frame: k < k_tx
    assert plan.suffix_set(1) == frozenset({2, 3, 4})
    assert plan.is_transmitted((1, 1)) and not plan.is_transmitted((2, 1))
    assert plan.is_transmitted((4, 0))  # I frame transmits fine scales too
    assert len(plan.tx_set()) == 5 + 2 + 2 + 2


def test_etime_index_matches_table() -> None:
    plan = IPPlan(frames=33, num_scales=2, k_tx=0)
    assert [plan.time_index(t) for t in range(1, 4)] == [0, 1, 2]
    assert plan.time_index(31) == 30
    with pytest.raises(ValueError):
        plan.time_index(0)  # I frame has no E_time


def test_window_sampling_covers_the_gop() -> None:
    plan = IPPlan(frames=33, num_scales=2, k_tx=0)
    width = 9
    assert plan.max_start(width) == plan.p_per_gop - width
    first = plan.window_at(0, width)
    last = plan.window_at(plan.max_start(width), width)
    assert first == tuple(range(1, 10))
    assert last == tuple(range(24, 33))  # reaches frame 32, which is now P, not I
    for window in (first, last):
        assert all(not plan.is_i(t) for t in window)
        assert all(1 <= plan.dt_i(t) <= 32 for t in window)
        assert all(0 <= plan.time_index(t) < plan.etime_size for t in window)

    gen = torch.Generator().manual_seed(0)
    starts = {plan.sample_start(width, gen) for _ in range(200)}
    assert min(starts) == 0 and max(starts) == plan.max_start(width)


def test_window_rejects_bad_width() -> None:
    plan = IPPlan(frames=33, num_scales=2, k_tx=0)
    with pytest.raises(ValueError):
        plan.check_window(0, plan.p_per_gop + 1)
    with pytest.raises(ValueError):
        plan.check_window(plan.max_start(9) + 1, 9)


def test_plan_for_grid_and_summary() -> None:
    grid = tiny_grid(frames=4, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    assert plan.frames == grid.frames and plan.num_scales == grid.num_scales
    assert len(plan.decode_order()) == grid.num_cells
    info = summarize(plan)
    assert info["i_frames"] == 1 and info["p_frames"] == 3
    assert info["tx_cells"] == 3 + 1 + 1 + 1


# ----------------------------------------------------------------------
# adapter slots
# ----------------------------------------------------------------------
def test_a2_is_columnar_and_ben_adds_past_finer() -> None:
    grid = tiny_grid(frames=4, scales=7)
    plan = plan_for_grid(grid, k_tx=1)
    cell = (3, 3)
    a2 = a2_slots(grid, plan, cell)
    ben = ben_slots(grid, plan, cell)

    assert all(slot.dk <= 0 for slot in a2)  # no past-finer in A2
    assert any(slot.dk > 0 for slot in ben)  # BEN reads finer cells of t-1
    assert tuple(s.cell for s in a2[:5]) == tuple(s.cell for s in ben[:5])
    # the extra BEN slots are exactly the past-finer diagonal
    assert {s.cell for s in ben} - {s.cell for s in a2} == {(4, 2), (5, 2), (6, 2)}
    assert kv_tokens(ben, grid) > kv_tokens(a2, grid)
    assert all(slot.role in ROLES for slot in a2 + ben)


def test_slots_dedup_short_equals_long_at_first_p() -> None:
    grid = tiny_grid(frames=4, scales=5)
    plan = plan_for_grid(grid, k_tx=1)
    cell = (2, 1)  # t_I = 0 == t - 1
    for geometry in ("a2", "ben"):
        slots = a2_slots(grid, plan, cell) if geometry == "a2" else ben_slots(grid, plan, cell)
        cells = [slot.cell for slot in slots]
        assert len(cells) == len(set(cells)), f"duplicate slot in {geometry}"
        assert (2, 0) in cells
        role_of = {slot.cell: slot.role for slot in slots}
        assert role_of[(2, 0)] == "short"  # earlier slot keeps the role


def test_slots_skip_out_of_range_scales() -> None:
    grid = tiny_grid(frames=4, scales=4)
    plan = plan_for_grid(grid, k_tx=1)
    for cell in ((0, 2), (3, 2)):  # coarsest has no coarser, finest has no finer
        for geometry in ("a2", "ben"):
            slots = a2_slots(grid, plan, cell) if geometry == "a2" else ben_slots(grid, plan, cell)
            assert slots, f"no slots for {cell} / {geometry}"
            for slot in slots:
                assert grid.contains(slot.cell)
                assert slot.cell[1] < cell[1] or slot.cell[1] == cell[1]
                if slot.cell[1] == cell[1]:
                    assert slot.cell[0] < cell[0]  # same-frame ref must be coarser
                    assert slot.role == "spatial"
                else:
                    assert slot.dt >= 1
                    assert slot.role != "spatial"
    assert not a2_slots(grid, plan, (0, 2)) or all(
        s.cell[0] < 0 or s.cell[1] < 2 for s in a2_slots(grid, plan, (0, 2))
    )


def test_i_frames_have_no_adapter() -> None:
    grid = tiny_grid(frames=4, scales=4)
    plan = plan_for_grid(grid, k_tx=1)
    with pytest.raises(ValueError):
        ben_slots(grid, plan, (2, 0))


def test_kv_token_accounting_reports_the_real_budget() -> None:
    grid = tiny_grid(frames=4, scales=7)
    plan = plan_for_grid(grid, k_tx=1)
    slots = ben_slots(grid, plan, (3, 3))
    by_role = kv_tokens_by_role(slots, grid)
    assert set(by_role) == set(ROLES)
    assert sum(by_role.values()) == kv_tokens(slots, grid)
    # A fine cell costs O(100) tokens here; that is why cell count != token count.
    assert by_role["short"] > 0


# ----------------------------------------------------------------------
# attention mask (D1: strictly frame-local)
# ----------------------------------------------------------------------
def test_spatial_mask_is_frame_local_and_scale_causal() -> None:
    grid = tiny_grid(frames=4, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    order = plan.decode_order()
    adjacency = cell_adjacency(grid, order, same_frame_context)

    assert_frame_local(adjacency, order)  # raises on any cross-frame edge
    index = {cell: i for i, cell in enumerate(order)}
    for cell in order:
        for other in order:
            expected = other[1] == cell[1] and other[0] <= cell[0]
            assert bool(adjacency[index[cell], index[other]]) == expected

    layout = TokenLayout.from_grid(grid, order)
    dense = token_mask(layout, adjacency)
    k1t2 = layout.token_slice((1, 2))
    k0t2 = layout.token_slice((0, 2))
    k1t1 = layout.token_slice((1, 1))
    assert dense[k1t2, k0t2].all()  # coarser cell of the same frame
    assert dense[k1t2, k1t2].all()  # inside-cell, parallel prediction
    assert not dense[k1t2, k1t1].any()  # previous frame never visible


def test_window_order_only_contains_window_frames() -> None:
    grid = tiny_grid(frames=33, scales=2)
    plan = plan_for_grid(grid, k_tx=0)
    window = plan.window_at(3, 9)
    order = plan.decode_order(window)
    assert {cell[1] for cell in order} == set(window)
    adjacency = cell_adjacency(grid, order, same_frame_context)
    assert_frame_local(adjacency, order)


# ----------------------------------------------------------------------
# 16:9 ladder (D3)
# ----------------------------------------------------------------------
def test_16_9_ladder_registration() -> None:
    register_169()
    register_169()  # idempotent
    assert is_registered()
    assert len(LADDER_169) == 13
    assert LADDER_169[-1] == LATENT_HW_169 == (45, 80)
    assert latent_hw("1M", H_DIV_W_169) == (45, 80)

    schedule = scales_for("1M", H_DIV_W_169)
    assert len(schedule) == 13
    assert schedule[-1] == (21, 45, 80)  # (t, h, w); t is forced to 1 per frame later
    assert schedule[0] == (1, 1, 1)
    assert resolve_ratio(H_DIV_W_169) == H_DIV_W_169


def test_unregistered_ratio_is_not_snapped_silently() -> None:
    register_169()
    with pytest.raises(KeyError):
        resolve_ratio(16 / 9)  # 1.778 is not a schedule; must not snap to 1.75
