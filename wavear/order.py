"""Cell orders used by the AR codec.

All functions return a *permutation* of ``grid.all_cells()``.  The order is
the AR factorization: it determines which cells are available when a target
cell is coded, and therefore the rate of the codec.

The three canonical orders are:

A. ``frame_major``      : t outer, k inner.  Frame-sequential; low delay (1 frame).
B. ``wavefront``        : n = k + t outer, k inner.  Offline; best rate.
C. ``grouped_low_delay``: frame groups of G; coarse scales first, then a
                          local wavefront inside the group.  Low delay (G frames).
"""

from __future__ import annotations

from typing import Iterable

from .grid import Cell, Grid


def _check_permutation(grid: Grid, order: Iterable[Cell]) -> tuple[Cell, ...]:
    order = tuple(order)
    if len(order) != grid.num_cells:
        raise ValueError(
            f"order has {len(order)} cells, expected {grid.num_cells}"
        )
    if len(set(order)) != len(order):
        raise ValueError("order contains duplicate cells")
    for cell in order:
        if not grid.contains(cell):
            raise ValueError(f"order contains invalid cell {cell}")
    return order


def frame_major(grid: Grid) -> tuple[Cell, ...]:
    """A: frame-by-frame, all scales inside a frame.

    This is the closest to ProGVC's I+P schedule: frame ``t`` is coded after
    frame ``t-1``; the latency is one frame.
    """
    return _check_permutation(
        grid, ((k, t) for t in range(grid.frames) for k in range(grid.num_scales))
    )


def scale_major(grid: Grid) -> tuple[Cell, ...]:
    """C: scale-by-scale, all frames inside a scale.

    This is the VAR / ProGVC-style "scale-major" order.  It has the best
    rate in the offline setting but a large latency (all frames of scale k
    must be available before scale k+1 starts).
    """
    return _check_permutation(
        grid, ((k, t) for k in range(grid.num_scales) for t in range(grid.frames))
    )


def wavefront(grid: Grid, tie: str = "k") -> tuple[Cell, ...]:
    """B: anti-diagonal wavefront, ``n = k + t``.

    ``tie='k'`` orders a diagonal by increasing scale; ``tie='t'`` orders it
    by increasing frame.  Both are valid wavefronts; the choice matters for
    the intra-diagonal attention mask and should be fixed per experiment.
    """
    if tie not in ("k", "t"):
        raise ValueError(f"tie must be 'k' or 't', got {tie!r}")
    cells = list(grid.all_cells())
    if tie == "k":
        cells.sort(key=lambda c: (c[0] + c[1], c[0], c[1]))
    else:
        cells.sort(key=lambda c: (c[0] + c[1], c[1], c[0]))
    return _check_permutation(grid, cells)


def _frame_groups(frames: int, group_size: int) -> Iterable[tuple[int, ...]]:
    """Frame 0 alone, then groups of ``group_size`` frames."""
    if group_size <= 0:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    yield (0,)
    start = 1
    while start < frames:
        yield tuple(range(start, min(start + group_size, frames)))
        start += group_size


def grouped_low_delay(
    grid: Grid,
    group_size: int = 3,
    coarse_scales: int = 10,
) -> tuple[Cell, ...]:
    """C': frame groups + coarse/fine split inside each group.

    ``t=0`` is intra-coded (all scales).  For each later group:

    1. the coarse scales ``k < coarse_scales`` for all frames of the group;
    2. the fine scales ``k >= coarse_scales`` ordered by ``k + t``.

    This is the "组内分层" variant: it keeps the latency at ``group_size``
    frames while letting the fine tokens use a local wavefront.
    """
    out: list[Cell] = []
    coarse_scales = max(0, min(coarse_scales, grid.num_scales))

    for group_index, frames in enumerate(_frame_groups(grid.frames, group_size)):
        if group_index == 0:
            # Intra frame: all scales, scale-major.
            out.extend((k, 0) for k in range(grid.num_scales))
            continue

        coarse = [
            (k, t)
            for t in frames
            for k in range(coarse_scales)
        ]
        fine = [
            (k, t)
            for t in frames
            for k in range(coarse_scales, grid.num_scales)
        ]
        coarse.sort(key=lambda c: (c[1], c[0]))
        fine.sort(key=lambda c: (c[0] + c[1], c[1], c[0]))
        out.extend(coarse)
        out.extend(fine)

    return _check_permutation(grid, out)


# ----------------------------------------------------------------------
# prefix helpers
# ----------------------------------------------------------------------
def prefix_by_diagonal(grid: Grid, n: int) -> frozenset[Cell]:
    """B-style prefix: ``k + t <= n``."""
    return frozenset(cell for cell in grid.all_cells() if cell[0] + cell[1] <= n)


def prefix_from_order(order: tuple[Cell, ...], num_cells: int) -> frozenset[Cell]:
    """First ``num_cells`` cells of an order, as a prefix."""
    if not 0 <= num_cells <= len(order):
        raise ValueError(
            f"num_cells must be in [0, {len(order)}], got {num_cells}"
        )
    return frozenset(order[:num_cells])


def is_order_prefix(order: tuple[Cell, ...], prefix: frozenset[Cell]) -> bool:
    """True iff ``prefix`` is exactly the first ``len(prefix)`` cells of ``order``."""
    return set(order[: len(prefix)]) == set(prefix)
