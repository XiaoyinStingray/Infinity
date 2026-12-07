"""Checkpoint key remap: block_chunks.N.module.M.* -> blocks.<n>.*"""

from __future__ import annotations

import pytest

from wavear.infinity_trunk import remap_block_chunk_keys


def test_remaps_chunked_block_keys() -> None:
    state = {
        "block_chunks.0.module.0.w": 1,
        "block_chunks.0.module.1.w": 2,
        "block_chunks.1.module.0.w": 3,
        "word_embed.weight": 9,
    }
    out, n_chunks = remap_block_chunk_keys(state, depth=4)
    assert n_chunks == 2
    assert out["blocks.0.w"] == 1 and out["blocks.1.w"] == 2 and out["blocks.2.w"] == 3
    assert out["word_embed.weight"] == 9


def test_leaves_a_flat_state_alone() -> None:
    state = {"blocks.0.w": 1}
    out, n_chunks = remap_block_chunk_keys(state, depth=4)
    assert n_chunks == 0 and out == state


def test_rejects_indivisible_depth() -> None:
    with pytest.raises(ValueError):
        remap_block_chunk_keys({"block_chunks.1.module.0.w": 1}, depth=5)
