"""Turn per-cell VAE codes and bits into a flat AR batch.

This is the bridge between the VAE / quantizer and the AR model:

    q_by_cell[cell]  : (B, d, h_k, w_k)   quantized residual at the native scale
    bits_by_cell[cell]: (B, h_k*w_k, d_bits) or (B, h_k, w_k, d_bits)
    sos              : (B, 1, d_in) or (B, N_0, d_in) for the first cell

The output ``x`` is the concatenation of the per-cell states in ``plan.order``;
``target`` is the concatenation of the per-cell bits.  The mask is kept in the
plan (``plan.adjacency`` / ``plan.layout``) and is not materialised here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .config import WaveARPlan
from .grid import Cell
from .state_builder import build_cell_state


@dataclass
class WaveARBatch:
    x: torch.Tensor  # (B, L, d_in)
    target: torch.Tensor  # (B, L, d_bits)
    plan: WaveARPlan

    @property
    def batch_size(self) -> int:
        return self.x.shape[0]

    @property
    def seq_len(self) -> int:
        return self.x.shape[1]

    def token_slice(self, cell: Cell) -> slice:
        return self.plan.layout.token_slice(cell)


def build_batch(
    plan: WaveARPlan,
    q_by_cell: dict[Cell, torch.Tensor],
    bits_by_cell: dict[Cell, torch.Tensor],
    sos: torch.Tensor | None = None,
    proj: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> WaveARBatch:
    """Build ``x`` / ``target`` for one video (or image) sample.

    Args:
        plan: the order / context / state plan.
        q_by_cell: quantized residual per cell, shape ``(B, d, h_k, w_k)``.
        bits_by_cell: target bits per cell, shape ``(B, h_k*w_k, d_bits)``
            or ``(B, h_k, w_k, d_bits)``.
        sos: start-of-sequence feature for the first cell.  Required when
            the first cell has an empty state (the usual case).
        proj: optional projection applied per cell, e.g. ``word_embed``.
    """
    if not q_by_cell:
        raise ValueError("q_by_cell is empty")
    batch_size = next(iter(q_by_cell.values())).shape[0]

    x_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []

    for cell in plan.order:
        if cell not in bits_by_cell:
            raise KeyError(f"missing target bits for cell {cell}")

        count = plan.grid.cell_tokens(cell[0])
        state = build_cell_state(q_by_cell, plan.grid, cell, plan.states[cell])

        if state is None:
            if sos is None:
                raise ValueError(
                    f"cell {cell} has an empty state; pass sos for the first cell"
                )
            if sos.ndim != 3 or sos.shape[0] != batch_size:
                raise ValueError(
                    f"sos must be (B, N, d) with B={batch_size}, got {tuple(sos.shape)}"
                )
            if sos.shape[1] == 1:
                x_cell = sos.expand(batch_size, count, sos.shape[-1])
            elif sos.shape[1] == count:
                x_cell = sos
            else:
                raise ValueError(
                    f"sos has {sos.shape[1]} tokens, cell {cell} needs {count}"
                )
        else:
            if state.shape[0] != batch_size:
                raise ValueError(
                    f"state for {cell} has batch {state.shape[0]}, expected {batch_size}"
                )
            x_cell = state.flatten(2).transpose(1, 2).contiguous()

        if proj is not None:
            x_cell = proj(x_cell)

        bits = bits_by_cell[cell]
        if bits.ndim == 4:
            bits = bits.reshape(batch_size, count, -1)
        if bits.shape[:2] != (batch_size, count):
            raise ValueError(
                f"bits for {cell} must be (B, {count}, d_bits), got {tuple(bits.shape)}"
            )

        x_parts.append(x_cell)
        y_parts.append(bits)

    x = torch.cat(x_parts, dim=1)
    target = torch.cat(y_parts, dim=1)
    return WaveARBatch(x=x, target=target, plan=plan)
