"""Token-layout tests: the off-by-one surface of the multi-frame forward.

Infinity's sequence has no shift (logits[i] predicts cell i), so the layout is
the single place where an off-by-one is possible -- and it is silent when
wrong (shapes still line up).  These tests pin it against the attention mask's
own token layout.
"""

from __future__ import annotations

import pytest
import torch

from wavear.context import same_frame_context
from wavear.grid import Grid, Scale
from wavear.ip import plan_for_grid
from wavear.layout import VideoLayout, check_target_alignment, tile_rope_cache
from wavear.mask import TokenLayout, cell_adjacency


def tiny_grid(frames: int = 4, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def test_layout_is_contiguous_and_matches_the_cell_order() -> None:
    grid = tiny_grid(frames=4, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    layout = VideoLayout.build(grid, plan)
    check_target_alignment(layout)

    assert layout.num_tokens == grid.num_cells * 0 + grid.frames * grid.tokens_per_frame
    cursor = 0
    for t in range(grid.frames):
        for k in range(grid.num_scales):
            sl = layout.token_slice((k, t))
            assert sl.start == cursor
            assert sl.stop - sl.start == grid.cell_tokens(k)
            cursor = sl.stop
    assert cursor == layout.num_tokens


def test_layout_agrees_with_the_attention_mask_layout() -> None:
    grid = tiny_grid(frames=4, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    order = plan.decode_order()
    layout = VideoLayout.build(grid, plan)
    mask_layout = TokenLayout.from_grid(grid, order)

    assert layout.num_tokens == mask_layout.num_tokens
    for cell in order:
        assert layout.token_slice(cell) == mask_layout.token_slice(cell)
    adjacency = cell_adjacency(grid, order, same_frame_context)
    assert adjacency.shape == (grid.num_cells, grid.num_cells)


def test_frame_slices_do_not_overlap() -> None:
    grid = tiny_grid(frames=5, scales=4)
    plan = plan_for_grid(grid, k_tx=2)
    layout = VideoLayout.build(grid, plan)
    seen = torch.zeros(layout.num_tokens, dtype=torch.long)
    for t in range(grid.frames):
        sl = layout.frame_slice(t)
        assert sl.stop - sl.start == grid.tokens_per_frame
        seen[sl] += 1
        assert layout.frame_offset(t) == sl.start
    assert bool((seen == 1).all())


def test_window_layout_only_holds_window_frames() -> None:
    grid = tiny_grid(frames=33, scales=2)
    plan = plan_for_grid(grid, k_tx=0)
    window = plan.window_at(3, 9)
    layout = VideoLayout.build(grid, plan, frames=window)
    assert layout.frames == window
    assert layout.num_tokens == len(window) * grid.tokens_per_frame
    assert layout.frame_offset(window[0]) == 0
    with pytest.raises(KeyError):
        layout.token_slice((0, 0))  # frame outside the window


def test_sos_slot_is_cell_zero() -> None:
    grid = tiny_grid(frames=3, scales=4)
    plan = plan_for_grid(grid, k_tx=1)
    layout = VideoLayout.build(grid, plan)
    for t in range(grid.frames):
        assert layout.is_sos_cell((0, t))
        assert not layout.is_sos_cell((1, t))
        # the SOS fills the whole k=0 slot
        assert layout.prefix_tokens(0) == 0


def test_rope_positions_restart_per_frame() -> None:
    grid = tiny_grid(frames=3, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    layout = VideoLayout.build(grid, plan)
    pos = layout.rope_positions(1)
    assert len(pos) == grid.tokens_per_frame
    assert pos[0] == 0
    assert pos[-1] == grid.tokens_per_frame - 1
    assert pos == sorted(pos)
    assert layout.rope_positions(2) == pos  # same spatial pattern every frame


def test_tile_rope_cache_repeats_per_frame() -> None:
    tokens_per_frame = 7
    half_dim = 4
    base = torch.arange(2 * tokens_per_frame * half_dim, dtype=torch.float32).reshape(
        2, 1, 1, 1, tokens_per_frame, half_dim
    )
    tiled = tile_rope_cache(base, frames=3, tokens_per_frame=tokens_per_frame)
    assert tiled.shape == (2, 1, 1, 1, 3 * tokens_per_frame, half_dim)
    for t in range(3):
        assert torch.equal(
            tiled[:, :, :, :, t * tokens_per_frame : (t + 1) * tokens_per_frame],
            base[:, :, :, :, :tokens_per_frame],
        )
    with pytest.raises(ValueError):
        tile_rope_cache(base, frames=2, tokens_per_frame=tokens_per_frame + 1)


def test_token_layout_from_a_window_layout() -> None:
    """from_grid needs every cell; a W-frame window is only a subset."""
    from wavear.mask import TokenLayout

    grid = tiny_grid(frames=6, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    window = plan.window_at(1, 2)
    layout = VideoLayout.build(grid, plan, frames=window)
    mask_layout = TokenLayout.from_layout(layout)
    assert mask_layout.num_tokens == layout.num_tokens
    for cell in layout.ranges:
        assert mask_layout.token_slice(cell) == layout.token_slice(cell)
    assert all(i < len(layout.ranges) for i in mask_layout.cell_index_of_token)
