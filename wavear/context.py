"""Context neighbourhoods for a target cell.

A context function returns the set of *cells* a target cell may attend to.
It is intentionally independent of the token layout: the mask module expands
a cell-level context into a token-level attention mask.

All functions accept an optional ``order`` argument so that they can share a
single call signature in :mod:`wavear.mask`.  Only :func:`causal_context`
uses it.
"""

from __future__ import annotations

from typing import Callable

from .grid import Cell, Grid


ContextFn = Callable[[Grid, Cell, tuple[Cell, ...] | None], frozenset[Cell]]


def _valid(grid: Grid, cell: Cell) -> bool:
    return grid.contains(cell)


def causal_context(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
) -> frozenset[Cell]:
    """All cells before ``cell`` in ``order`` (standard AR / VAR baseline)."""
    if order is None:
        raise ValueError("causal_context requires an order")
    try:
        index = order.index(cell)
    except ValueError as exc:
        raise ValueError(f"cell {cell} is not in the order") from exc
    return frozenset(order[:index])


def diagonal_context(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
    depth: int = 2,
) -> frozenset[Cell]:
    """The previous ``depth`` anti-diagonals ``k + t = n - 1, ..., n - depth``.

    This is the ``D`` set of PLAN_v7_wavefront §3.4.  It deliberately allows
    cross-scale / cross-frame neighbours such as ``(k+1, t-1)``; a band mask
    that only looks at one scale would block the wavefront.
    """
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    k, t = cell
    n = k + t
    out: set[Cell] = set()
    for d in range(1, depth + 1):
        out.update(grid.diagonal(n - d))
    out.discard(cell)
    return frozenset(out)


def same_scale_history(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
) -> frozenset[Cell]:
    """``S``: same scale, earlier frames ``(k, t')`` with ``t' < t``."""
    k, t = cell
    return frozenset((k, t2) for t2 in range(t))


def prev_scale_history(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
) -> frozenset[Cell]:
    """``P``: previous scale, earlier frames ``(k-1, t')`` with ``t' < t``."""
    k, t = cell
    if k == 0:
        return frozenset()
    return frozenset((k - 1, t2) for t2 in range(t))


def anchor(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
) -> frozenset[Cell]:
    """``I``: the ``(0, 0)`` intra anchor, if it is not the target itself."""
    if cell == (0, 0) or not _valid(grid, (0, 0)):
        return frozenset()
    return frozenset({(0, 0)})


def wavefront_context(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
    depth: int = 2,
) -> frozenset[Cell]:
    """B's context: only the previous anti-diagonals (``D``)."""
    return diagonal_context(grid, cell, order, depth=depth)


def ben_context(
    grid: Grid,
    cell: Cell,
    order: tuple[Cell, ...] | None = None,
    depth: int = 2,
) -> frozenset[Cell]:
    """BEN context: ``D u S u P u I`` (PLAN_v7_wavefront §3.4 D)."""
    ctx = set(diagonal_context(grid, cell, order, depth=depth))
    ctx.update(same_scale_history(grid, cell, order))
    ctx.update(prev_scale_history(grid, cell, order))
    ctx.update(anchor(grid, cell, order))
    ctx.discard(cell)
    return frozenset(ctx)
