"""Cell-level and token-level attention masks.

The cell-level adjacency matrix is small (``K * T`` squared) and is the
canonical representation.  The token-level mask is its Kronecker expansion:
all tokens of a cell share the same context, and tokens inside the same cell
are visible to each other (the cell is predicted in parallel).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch

from .context import ContextFn
from .grid import Cell, Grid


@dataclass(frozen=True)
class TokenLayout:
    """Maps a cell order to contiguous token ranges.

    ``order`` is a permutation of all cells.  Cell ``order[i]`` owns the token
    range ``[start_i, start_i + N_k)`` in the flat AR sequence.  Tokens inside
    a cell are row-major over ``(h_k, w_k)``.
    """

    order: tuple[Cell, ...]
    cells: tuple[Cell, ...]
    ranges: dict[Cell, slice]
    cell_index_of_token: tuple[int, ...]
    num_tokens: int

    @classmethod
    def from_grid(cls, grid: Grid, order: Iterable[Cell]) -> "TokenLayout":
        order = tuple(order)
        if len(order) != grid.num_cells or len(set(order)) != len(order):
            raise ValueError("order must be a permutation of all cells")

        ranges: dict[Cell, slice] = {}
        cell_index_of_token: list[int] = []
        cursor = 0
        for cell_index, cell in enumerate(order):
            if not grid.contains(cell):
                raise ValueError(f"invalid cell {cell}")
            count = grid.cell_tokens(cell[0])
            ranges[cell] = slice(cursor, cursor + count)
            cell_index_of_token.extend([cell_index] * count)
            cursor += count

        return cls(
            order=order,
            cells=order,
            ranges=ranges,
            cell_index_of_token=tuple(cell_index_of_token),
            num_tokens=cursor,
        )

    @classmethod
    def from_layout(cls, layout) -> "TokenLayout":
        """Build from a :class:`wavear.layout.VideoLayout` (a *window*, not the
        whole clip).  ``from_grid`` requires a permutation of every cell, which
        a W-frame training window is not."""
        order = tuple(layout.ranges)
        return cls(
            order=order,
            cells=order,
            ranges=dict(layout.ranges),
            cell_index_of_token=tuple(layout.segment_of_token().tolist()),
            num_tokens=layout.num_tokens,
        )

    def cell_index(self, cell: Cell) -> int:
        return self.cells.index(cell)

    def token_slice(self, cell: Cell) -> slice:
        return self.ranges[cell]


def cell_adjacency(
    grid: Grid,
    order: tuple[Cell, ...],
    context_fn: ContextFn,
    available: Iterable[Cell] | None = None,
) -> torch.Tensor:
    """Build a ``[num_cells, num_cells]`` boolean adjacency matrix.

    ``adj[i, j]`` is True iff cell ``j`` is in the context of cell ``i``.

    Args:
        grid: the cell grid.
        order: the AR order (used by ``causal_context`` and for indexing).
        context_fn: ``(grid, cell, order) -> frozenset[Cell]``.
        available: optional set of cells that may be attended to.  Use this
            for a truncated prefix at inference time.  ``None`` means all
            context cells are available (training with a full sequence).
    """
    order = tuple(order)
    index = {cell: i for i, cell in enumerate(order)}
    if len(index) != len(order):
        raise ValueError("order contains duplicate cells")

    available_set = None if available is None else frozenset(available)
    adjacency = torch.zeros((len(order), len(order)), dtype=torch.bool)

    for i, cell in enumerate(order):
        context = context_fn(grid, cell, order)
        for other in context:
            if available_set is not None and other not in available_set:
                continue
            j = index.get(other)
            if j is None:
                continue
            adjacency[i, j] = True

    return adjacency


def token_mask(
    layout: TokenLayout,
    adjacency: torch.Tensor,
    include_self: bool = True,
    max_elements: int = 200_000_000,
    force: bool = False,
) -> torch.Tensor:
    """Expand a cell adjacency into a dense ``[L, L]`` token mask.

    ``include_self`` makes tokens inside the same cell visible to each other.
    The dense mask is convenient for tiny grids and unit tests; for real
    training use :func:`token_mask_mod` with FlexAttention instead.

    ``max_elements`` guards against accidentally allocating a huge mask;
    pass ``force=True`` to override.
    """
    length = layout.num_tokens
    if not force and length * length > max_elements:
        raise ValueError(
            f"dense token mask would be {length}x{length} = {length * length} "
            f"elements; use token_mask_mod for this grid"
        )

    cell_of_token = torch.as_tensor(
        layout.cell_index_of_token, dtype=torch.long, device=adjacency.device
    )
    mask = adjacency[cell_of_token[:, None], cell_of_token[None, :]]
    if include_self:
        mask = mask | (cell_of_token[:, None] == cell_of_token[None, :])
    return mask


def token_mask_mod(
    layout: TokenLayout,
    adjacency: torch.Tensor,
    include_self: bool = True,
    device: str | torch.device = "cuda",
) -> Callable[[object, object, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return a FlexAttention ``mask_mod(b, h, q_idx, kv_idx)``.

    The closure captures the token -> cell index map and the cell adjacency.
    Both are small; the per-call work is two integer gathers and one boolean
    lookup.
    """
    cell_of_token = torch.as_tensor(
        layout.cell_index_of_token, dtype=torch.long, device=device
    )
    adjacency = adjacency.to(device=device)

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ANN001 - FlexAttention signature
        q_cell = cell_of_token[q_idx]
        kv_cell = cell_of_token[kv_idx]
        allowed = adjacency[q_cell, kv_cell]
        if include_self:
            allowed = allowed | (q_cell == kv_cell)
        return allowed

    return mask_mod
