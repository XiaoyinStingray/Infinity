from __future__ import annotations

import pytest
import torch

from wavear.context import (
    anchor,
    ben_context,
    causal_context,
    diagonal_context,
    prev_scale_history,
    same_scale_history,
    wavefront_context,
)
from wavear.grid import Grid, Scale
from wavear.mask import TokenLayout, cell_adjacency, token_mask, token_mask_mod
from wavear.order import (
    frame_major,
    grouped_low_delay,
    is_order_prefix,
    prefix_by_diagonal,
    prefix_from_order,
    scale_major,
    wavefront,
)


@pytest.fixture()
def grid() -> Grid:
    return Grid(
        scales=(
            Scale(0, 1, 1),
            Scale(1, 2, 2),
            Scale(2, 3, 3),
        ),
        frames=4,
    )


def test_grid_shapes(grid: Grid) -> None:
    assert grid.num_scales == 3
    assert grid.num_cells == 12
    assert grid.tokens_per_frame == 1 + 4 + 9
    assert grid.num_tokens == 4 * 14
    assert grid.cell_tokens(0) == 1
    assert grid.cell_tokens(2) == 9
    assert grid.diagonal(0) == ((0, 0),)
    assert grid.diagonal(1) == ((0, 1), (1, 0))
    assert grid.diagonal(2) == ((0, 2), (1, 1), (2, 0))
    assert grid.diagonal(5) == ((2, 3),)


def test_orders_are_permutations(grid: Grid) -> None:
    expected = set(grid.all_cells())
    for order in (
        frame_major(grid),
        scale_major(grid),
        wavefront(grid, tie="k"),
        wavefront(grid, tie="t"),
        grouped_low_delay(grid, group_size=2, coarse_scales=1),
    ):
        assert len(order) == grid.num_cells
        assert set(order) == expected


def test_frame_major_and_scale_major(grid: Grid) -> None:
    a = frame_major(grid)
    assert [cell[1] for cell in a] == sorted(cell[1] for cell in a)
    assert a[0] == (0, 0) and a[-1] == (2, 3)

    c = scale_major(grid)
    assert [cell[0] for cell in c] == sorted(cell[0] for cell in c)
    assert c[0] == (0, 0) and c[-1] == (2, 3)


def test_wavefront_is_non_decreasing(grid: Grid) -> None:
    order = wavefront(grid, tie="k")
    diagonals = [k + t for k, t in order]
    assert diagonals == sorted(diagonals)
    assert order[0] == (0, 0)
    assert order[-1] == (2, 3)


def test_grouped_low_delay_structure(grid: Grid) -> None:
    order = grouped_low_delay(grid, group_size=2, coarse_scales=1)
    # t=0 is intra and comes first, all scales.
    assert order[:3] == ((0, 0), (1, 0), (2, 0))
    # In the first non-intra group (t=1,2), coarse (k=0) precedes fine (k>=1).
    first_group = [cell for cell in order if cell[1] in (1, 2)]
    coarse_positions = [i for i, (k, _) in enumerate(first_group) if k < 1]
    fine_positions = [i for i, (k, _) in enumerate(first_group) if k >= 1]
    assert max(coarse_positions) < min(fine_positions)
    # Every cell appears exactly once.
    assert set(order) == set(grid.all_cells())


def test_diagonal_context(grid: Grid) -> None:
    cell = (2, 2)  # n = 4
    ctx = diagonal_context(grid, cell, depth=2)
    expected = {
        (0, 3), (1, 2), (2, 1),  # n = 3
        (0, 2), (1, 1), (2, 0),  # n = 2
    }
    assert ctx == expected
    assert cell not in ctx


def test_ben_context(grid: Grid) -> None:
    cell = (2, 2)
    assert diagonal_context(grid, cell, depth=2) <= ben_context(grid, cell, depth=2)
    assert same_scale_history(grid, cell) == {(2, 0), (2, 1)}
    assert prev_scale_history(grid, cell) == {(1, 0), (1, 1)}
    assert anchor(grid, cell) == {(0, 0)}
    ctx = ben_context(grid, cell, depth=2)
    assert {(2, 0), (2, 1), (1, 0), (1, 1), (0, 0)} <= ctx
    # No future cell is ever in the context.
    assert all(k + t < 4 for k, t in ctx)


def test_causal_context(grid: Grid) -> None:
    order = wavefront(grid, tie="k")
    cell = (2, 2)
    index = order.index(cell)
    ctx = causal_context(grid, cell, order)
    assert ctx == frozenset(order[:index])
    assert len(ctx) == index


def test_prefix_helpers(grid: Grid) -> None:
    order = wavefront(grid, tie="k")
    prefix = prefix_by_diagonal(grid, 3)
    assert all(k + t <= 3 for k, t in prefix)
    assert len(prefix) == sum(1 for k, t in grid.all_cells() if k + t <= 3)

    first = prefix_from_order(order, 5)
    assert first == frozenset(order[:5])
    assert is_order_prefix(order, first)
    assert not is_order_prefix(order, frozenset({(2, 3)}))


def test_cell_adjacency_and_token_mask(grid: Grid) -> None:
    order = wavefront(grid, tie="k")
    layout = TokenLayout.from_grid(grid, order)
    assert layout.num_tokens == grid.num_tokens

    adjacency = cell_adjacency(grid, order, ben_context)
    assert adjacency.shape == (grid.num_cells, grid.num_cells)

    target_index = order.index((2, 2))
    allowed = {order[j] for j in range(len(order)) if adjacency[target_index, j]}
    assert allowed == set(ben_context(grid, (2, 2)))
    assert (2, 3) not in allowed  # future
    assert (2, 2) not in allowed  # self is added by the token mask

    mask = token_mask(layout, adjacency, include_self=True)
    assert mask.shape == (grid.num_tokens, grid.num_tokens)

    target_slice = layout.token_slice((2, 2))
    future_slice = layout.token_slice((2, 3))
    assert mask[target_slice, future_slice].sum() == 0
    # Tokens inside the same cell see each other.
    assert mask[target_slice, target_slice].all()


def test_token_mask_mod_matches_dense(grid: Grid) -> None:
    order = wavefront(grid, tie="k")
    layout = TokenLayout.from_grid(grid, order)
    adjacency = cell_adjacency(grid, order, ben_context)
    dense = token_mask(layout, adjacency, include_self=True)
    mod = token_mask_mod(layout, adjacency, include_self=True, device="cpu")

    for q in (0, 3, 10, 20, 40):
        for kv in (0, 2, 7, 19, 35, 55):
            assert bool(mod(None, None, q, kv)) == bool(dense[q, kv])


def test_state_cells(grid: Grid) -> None:
    from wavear.state import state_cells, state_cells_context, state_cells_prefix

    order = wavefront(grid, tie="k")
    cell = (2, 2)
    prefix = state_cells_prefix(grid, order, cell)
    assert prefix == frozenset(order[: order.index(cell)])
    assert state_cells(grid, order, cell, policy="prefix") == prefix

    ctx = state_cells_context(grid, order, cell, ben_context)
    assert ctx == ben_context(grid, cell)
    assert state_cells(grid, order, cell, policy="context", context_fn=ben_context) == ctx


def test_state_builder(grid: Grid) -> None:
    from wavear.state import state_cells_prefix
    from wavear.state_builder import build_cell_state, build_states

    q_by_cell = {
        cell: torch.ones(1, 2, grid.scale(cell[0]).height, grid.scale(cell[0]).width)
        for cell in grid.all_cells()
    }
    order = wavefront(grid, tie="k")
    target = (2, 1)
    cells = state_cells_prefix(grid, order, target)
    state = build_cell_state(q_by_cell, grid, target, cells)
    assert state is not None
    assert state.shape == (1, 2, 3, 3)
    # Every source contributes 1.0 after resampling, so the sum is |cells|.
    assert torch.allclose(state, torch.full_like(state, float(len(cells))))

    empty = build_cell_state(q_by_cell, grid, (0, 0), frozenset())
    assert empty is None

    states = build_states(grid, order, policy="prefix")
    assert states[(0, 0)] == frozenset()
    assert states[target] == cells


def test_config_variants() -> None:
    from wavear.config import WaveARConfig

    for order in ("frame_major", "scale_major", "wavefront", "grouped"):
        for context in ("causal", "wavefront", "ben"):
            cfg = WaveARConfig(
                pn="0.06M",
                frames=5,
                order=order,
                context=context,
                state="prefix",
            )
            plan = cfg.build_plan()
            assert plan.grid.num_cells == 7 * 5
            assert len(plan.order) == plan.grid.num_cells
            assert plan.layout.num_tokens == plan.grid.num_tokens
            assert plan.adjacency.shape == (plan.grid.num_cells, plan.grid.num_cells)
            assert plan.states[(0, 0)] == frozenset()
            assert plan.summary()["cells"] == 35

    cfg = WaveARConfig(order="wavefront", context="ben", state="context")
    plan = cfg.build_plan()
    target = (3, 4)
    assert plan.states[target] == ben_context(plan.grid, target)

    assert WaveARConfig(order="frame_major").resolved_context == "causal"
    assert WaveARConfig(order="scale_major").resolved_context == "causal"
    assert WaveARConfig(order="wavefront").resolved_context == "ben"
    assert WaveARConfig(order="grouped").resolved_context == "ben"


def test_build_batch() -> None:
    from wavear.batch import build_batch
    from wavear.config import WaveARConfig

    plan = WaveARConfig(
        pn="0.06M", frames=2, order="wavefront", context="ben", state="prefix"
    ).build_plan()
    q = {
        cell: torch.randn(
            1, 2, plan.grid.scale(cell[0]).height, plan.grid.scale(cell[0]).width
        )
        for cell in plan.grid.all_cells()
    }
    bits = {
        cell: torch.randint(
            0, 2, (1, plan.grid.cell_tokens(cell[0]), 2)
        )
        for cell in plan.grid.all_cells()
    }
    sos = torch.zeros(1, 1, 2)

    batch = build_batch(plan, q, bits, sos)
    assert batch.x.shape == (1, plan.layout.num_tokens, 2)
    assert batch.target.shape == (1, plan.layout.num_tokens, 2)

    first = plan.order[0]
    first_slice = batch.token_slice(first)
    assert torch.equal(batch.x[:, first_slice], torch.zeros_like(batch.x[:, first_slice]))
    assert torch.equal(batch.target[:, first_slice], bits[first])

    bits_4d = {
        cell: value.reshape(
            1, plan.grid.scale(cell[0]).height, plan.grid.scale(cell[0]).width, 2
        )
        for cell, value in bits.items()
    }
    batch_4d = build_batch(plan, q, bits_4d, sos)
    assert torch.equal(batch_4d.target, batch.target)

    proj = torch.nn.Linear(2, 5)
    batch_proj = build_batch(plan, q, bits, sos, proj=proj)
    assert batch_proj.x.shape == (1, plan.layout.num_tokens, 5)


def test_schedule() -> None:
    from wavear.schedule import build_image_grid, build_video_grid

    image = build_image_grid("0.06M", frames=1)
    assert image.num_scales == 7
    assert image.scales[-1].height == 16
    assert image.scales[-1].width == 16

    video = build_video_grid("0.06M", frames=33)
    assert video.num_scales == 7
    assert video.frames == 33
    assert video.num_cells == 7 * 33
    assert video.num_tokens == 33 * image.tokens_per_frame
