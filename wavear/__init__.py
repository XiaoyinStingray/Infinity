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
    assert_frame_local,
    ben_context,
    causal_context,
    diagonal_context,
    is_frame_local,
    prev_scale_history,
    same_frame_context,
    same_scale_history,
    wavefront_context,
)
from .ip import IPPlan, plan_for_grid
from .layout import VideoLayout, tile_rope_cache
from .model import (
    AdapterStep,
    CellInput,
    adapter_hooks,
    apply_adapters,
    assemble_input,
    install_adapter_hooks,
    run_blocks,
)
from .infinity_trunk import TemporalInfinity, TemporalAttn, null_label, prepare_text
from .protocol import Bitstream, Decoder, Encoder, Header, RawBitCoder
from .temporal import DenseTemporal, RefKV, RefRoles, TemporalAdapter, refs_from_slots
from .token import ClipCodes, bits_to_codes, codesum_at, encode_clip, encode_frame, scale_schedule
from .train import TrainConfig, bit_cross_entropy, run, step_metrics
from .mask import TokenLayout, cell_adjacency, token_mask, token_mask_mod
from .resolution import H_DIV_W_169, LATENT_HW_169, register_169
from .slots import Slot, a2_slots, ben_slots, kv_tokens, ref_slots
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
    "same_frame_context",
    "is_frame_local",
    "assert_frame_local",
    "TokenLayout",
    "cell_adjacency",
    "token_mask",
    "token_mask_mod",
    "IPPlan",
    "plan_for_grid",
    "VideoLayout",
    "tile_rope_cache",
    "CellInput",
    "AdapterStep",
    "assemble_input",
    "apply_adapters",
    "install_adapter_hooks",
    "adapter_hooks",
    "run_blocks",
    "DenseTemporal",
    "TemporalAdapter",
    "RefRoles",
    "RefKV",
    "refs_from_slots",
    "ClipCodes",
    "encode_clip",
    "encode_frame",
    "codesum_at",
    "bits_to_codes",
    "scale_schedule",
    "Header",
    "Bitstream",
    "Encoder",
    "Decoder",
    "RawBitCoder",
    "TemporalInfinity",
    "TemporalAttn",
    "prepare_text",
    "null_label",
    "TrainConfig",
    "bit_cross_entropy",
    "step_metrics",
    "run",
    "Slot",
    "ref_slots",
    "a2_slots",
    "ben_slots",
    "kv_tokens",
    "H_DIV_W_169",
    "LATENT_HW_169",
    "register_169",
    "state_cells",
    "state_cells_prefix",
    "state_cells_context",
    "build_cell_state",
    "build_states",
    "build_image_grid",
    "build_video_grid",
]
