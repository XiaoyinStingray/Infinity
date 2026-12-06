"""Wavefront / temporal order utilities for the Infinity AR codec.

This package only defines the *token grid*, the *cell order*, the
*context neighbourhood* and the *attention mask*.  It does not touch the
Infinity model, the VAE or the entropy coder, so it can be unit-tested on
CPU and reused by both the image and the video experiments.

Terminology
-----------
cell        : (scale_index k, frame_index t)
token       : one spatial position inside a cell; a cell has h_k * w_k tokens
order       : a permutation of all cells; defines the AR factorization
context     : the set of cells a target cell may attend to
prefix      : the cells that are transmitted / already decoded
state       : the cells whose quantized code-sum is fed to the AR as input
"""

from .batch import WaveARBatch, build_batch
from .config import WaveARConfig, WaveARPlan
from .grid import Cell, Grid, Scale
from .order import (
    frame_major,
    grouped_low_delay,
    is_order_prefix,
    prefix_by_diagonal,
    prefix_from_order,
    scale_major,
    wavefront,
)
from .context import (
    anchor,
    ben_context,
    causal_context,
    diagonal_context,
    prev_scale_history,
    same_scale_history,
    wavefront_context,
)
from .mask import TokenLayout, cell_adjacency, token_mask, token_mask_mod
from .state import state_cells, state_cells_context, state_cells_prefix
from .state_builder import build_cell_state, build_states
from .schedule import build_image_grid, build_video_grid

__all__ = [
    "WaveARConfig",
    "WaveARPlan",
    "WaveARBatch",
    "build_batch",
    "Cell",
    "Grid",
    "Scale",
    "frame_major",
    "scale_major",
    "wavefront",
    "grouped_low_delay",
    "prefix_by_diagonal",
    "prefix_from_order",
    "is_order_prefix",
    "causal_context",
    "diagonal_context",
    "same_scale_history",
    "prev_scale_history",
    "anchor",
    "wavefront_context",
    "ben_context",
    "TokenLayout",
    "cell_adjacency",
    "token_mask",
    "token_mask_mod",
    "state_cells",
    "state_cells_prefix",
    "state_cells_context",
    "build_cell_state",
    "build_states",
    "build_image_grid",
    "build_video_grid",
]
