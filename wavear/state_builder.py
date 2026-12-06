"""Build the AR input state (the code-sum) for a target cell.

Infinity's AR does not consume token ids; it consumes the accumulated
quantized residual (the "code-sum") of the cells that are already available.
This module implements that accumulation for an arbitrary cell grid and an
arbitrary state set, so the same code works for frame-major, wavefront and
grouped orders.

Each ``q[cell]`` is the quantized residual at the cell's *native* scale
(before upsampling), shape ``(B, d, h_k, w_k)``.  To build the state for a
target at scale ``k`` we resample every source to the full scale, add them,
and resample the sum to ``(h_k, w_k)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .context import ContextFn
from .grid import Cell, Grid
from .state import state_cells


def _resize(x: torch.Tensor, size: tuple[int, int], up_mode: str, down_mode: str) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    is_up = x.shape[-2] * x.shape[-1] < size[0] * size[1]
    mode = up_mode if is_up else down_mode
    kwargs = {"size": size, "mode": mode}
    if mode in ("bilinear", "trilinear", "bicubic"):
        kwargs["align_corners"] = False
    return F.interpolate(x, **kwargs)


def build_cell_state(
    q_by_cell: dict[Cell, torch.Tensor],
    grid: Grid,
    target: Cell,
    cells: frozenset[Cell] | set[Cell],
    up_mode: str = "bilinear",
    down_mode: str = "area",
    full_size: tuple[int, int] | None = None,
) -> torch.Tensor | None:
    """Sum the resampled codes of ``cells`` at the target cell's scale.

    The accumulation is done at the last scale's resolution (the "full"
    resolution) and then resampled to the target scale, mirroring Infinity's
    ``cum_var_input``.  Pass ``full_size`` to override the full resolution.

    Returns ``None`` when ``cells`` is empty.  The caller should use the
    text / start-of-sequence embedding for that case (typically ``(0, 0)``).
    """
    if not cells:
        return None

    if full_size is None:
        full_size = (grid.scales[-1].height, grid.scales[-1].width)
    target_size = (grid.scale(target[0]).height, grid.scale(target[0]).width)

    total: torch.Tensor | None = None
    for src in cells:
        if src not in q_by_cell:
            raise KeyError(f"missing code for source cell {src}")
        q = q_by_cell[src]
        if q.ndim != 4:
            raise ValueError(
                f"q_by_cell[{src}] must be (B, d, h, w), got {tuple(q.shape)}"
            )
        q = _resize(q, full_size, up_mode=up_mode, down_mode=down_mode)
        total = q if total is None else total + q

    assert total is not None
    return _resize(total, target_size, up_mode=up_mode, down_mode=down_mode)


def build_states(
    grid: Grid,
    order: tuple[Cell, ...],
    policy: str = "prefix",
    context_fn: ContextFn | None = None,
) -> dict[Cell, frozenset[Cell]]:
    """Precompute the state set for every cell of an order."""
    return {
        cell: state_cells(grid, order, cell, policy=policy, context_fn=context_fn)
        for cell in order
    }
