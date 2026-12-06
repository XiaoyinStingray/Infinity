"""One config object for the v1 wavefront experiments.

The config only covers the AR factorization (grid / order / context / state).
Model, VAE and entropy-coder settings live in the training script.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .context import ben_context, causal_context, wavefront_context
from .grid import Cell, Grid
from .mask import TokenLayout, cell_adjacency
from .order import (
    frame_major,
    grouped_low_delay,
    scale_major,
    wavefront,
)
from .schedule import build_video_grid
from .state import state_cells
from .state_builder import build_states


@dataclass(frozen=True)
class WaveARConfig:
    # grid
    pn: str = "0.06M"
    h_div_w: float = 1.0
    frames: int = 33

    # order
    order: str = "wavefront"  # frame_major | scale_major | wavefront | grouped
    tie: str = "k"  # wavefront tie-break: k | t
    group_size: int = 3  # grouped_low_delay
    coarse_scales: int = 2  # grouped_low_delay

    # context / state
    context: str = "auto"  # auto | causal | wavefront | ben
    state: str = "prefix"  # prefix | context

    @property
    def resolved_context(self) -> str:
        """``auto`` picks causal for A/C2 and BEN for B/C."""
        if self.context != "auto":
            return self.context
        return "causal" if self.order in ("frame_major", "scale_major") else "ben"

    def build_grid(self) -> Grid:
        return build_video_grid(self.pn, self.h_div_w, self.frames)

    def build_order(self, grid: Grid) -> tuple[Cell, ...]:
        if self.order == "frame_major":
            return frame_major(grid)
        if self.order == "scale_major":
            return scale_major(grid)
        if self.order == "wavefront":
            return wavefront(grid, tie=self.tie)
        if self.order == "grouped":
            return grouped_low_delay(
                grid,
                group_size=self.group_size,
                coarse_scales=self.coarse_scales,
            )
        raise ValueError(f"unknown order {self.order!r}")

    def build_context_fn(self):
        context = self.resolved_context
        if context == "causal":
            return causal_context
        if context == "wavefront":
            return wavefront_context
        if context == "ben":
            return ben_context
        raise ValueError(f"unknown context {context!r}")

    def build_plan(self) -> "WaveARPlan":
        grid = self.build_grid()
        order = self.build_order(grid)
        layout = TokenLayout.from_grid(grid, order)
        context_fn = self.build_context_fn()
        adjacency = cell_adjacency(grid, order, context_fn)
        states = build_states(
            grid, order, policy=self.state, context_fn=context_fn
        )
        return WaveARPlan(
            config=self,
            grid=grid,
            order=order,
            layout=layout,
            adjacency=adjacency,
            states=states,
        )


@dataclass(frozen=True)
class WaveARPlan:
    config: WaveARConfig
    grid: Grid
    order: tuple[Cell, ...]
    layout: TokenLayout
    adjacency: torch.Tensor
    states: dict[Cell, frozenset[Cell]]

    def summary(self) -> dict[str, object]:
        return {
            "pn": self.config.pn,
            "frames": self.grid.frames,
            "scales": self.grid.num_scales,
            "cells": self.grid.num_cells,
            "tokens": self.layout.num_tokens,
            "order": self.config.order,
            "context": self.config.resolved_context,
            "state": self.config.state,
            "adjacency_nnz": int(self.adjacency.sum().item()),
        }
