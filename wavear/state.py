"""Which cells contribute to the AR input state.

In Infinity the AR input at scale ``k`` is the *code-sum* of all previous
scales, not the token ids.  The same idea carries over to the temporal grid:
the input at cell ``(k, t)`` is built from a set of cells ``state_cells``.

There are two reasonable policies:

``prefix``
    All cells before ``(k, t)`` in the AR order.  This is the closest to
    Infinity's ``x_BLC_wo_prefix`` and is the v1 default.

``context``
    Only the cells in the attention context (``D`` or ``BEN``).  This is a
    sparse state; it saves compute but gives the model less information.

The attention mask and the state policy are independent: you can attend to
a context subset while still feeding the full prefix as state.
"""

from __future__ import annotations

from .context import ContextFn
from .grid import Cell, Grid


def state_cells_prefix(
    grid: Grid,
    order: tuple[Cell, ...],
    cell: Cell,
) -> frozenset[Cell]:
    """All cells before ``cell`` in ``order`` (v1 default)."""
    try:
        index = order.index(cell)
    except ValueError as exc:
        raise ValueError(f"cell {cell} is not in the order") from exc
    return frozenset(order[:index])


def state_cells_context(
    grid: Grid,
    order: tuple[Cell, ...],
    cell: Cell,
    context_fn: ContextFn,
) -> frozenset[Cell]:
    """Only the cells in the attention context."""
    return context_fn(grid, cell, order)


def state_cells(
    grid: Grid,
    order: tuple[Cell, ...],
    cell: Cell,
    policy: str = "prefix",
    context_fn: ContextFn | None = None,
) -> frozenset[Cell]:
    """Dispatch by policy name; ``context`` requires ``context_fn``."""
    if policy == "prefix":
        return state_cells_prefix(grid, order, cell)
    if policy == "context":
        if context_fn is None:
            raise ValueError("policy='context' requires context_fn")
        return state_cells_context(grid, order, cell, context_fn)
    raise ValueError(f"unknown state policy {policy!r}; use 'prefix' or 'context'")
