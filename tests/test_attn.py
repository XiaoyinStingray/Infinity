"""Block-causal attention must equal the masked dense reference exactly."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from wavear.attn import BlockCausalAttn


def dense_block_causal(q, k, v, ends, scale=None):
    length = q.shape[2]
    allowed = torch.zeros(length, length, dtype=torch.bool)
    starts = (0,) + tuple(ends[:-1])
    for start, end in zip(starts, ends):
        allowed[start:end, :end] = True
    mask = torch.zeros(1, 1, length, length, dtype=q.dtype)
    mask = mask.masked_fill(~allowed, float("-inf"))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


def test_matches_the_dense_masked_reference() -> None:
    torch.manual_seed(0)
    sizes = (1, 4, 9, 16)
    attn = BlockCausalAttn(sizes)
    q = torch.randn(1, 3, sum(sizes), 8)
    k = torch.randn(1, 3, sum(sizes), 8)
    v = torch.randn(1, 3, sum(sizes), 8)
    got = attn(q, k, v)
    ref = dense_block_causal(q, k, v, attn.ends)
    assert torch.allclose(got, ref, atol=1e-6), (got - ref).abs().max()


def test_frame_locality_is_enforced_by_the_caller() -> None:
    attn = BlockCausalAttn((1, 4))
    assert attn.length == 5
    with pytest.raises(ValueError):
        attn(torch.randn(1, 1, 6, 8), torch.randn(1, 1, 6, 8), torch.randn(1, 1, 6, 8))
    with pytest.raises(ValueError):
        BlockCausalAttn((0, 4))
