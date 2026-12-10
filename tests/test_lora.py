"""P-only LoRA: bit-identity, gradients, and checkpoint safety.

These tests exist because every failure mode here is silent: the run would look
healthy while the I frame drifts (breaks the k13 baseline) or the recompute uses
a different weight (breaks the gradient without raising).
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from wavear.lora import (
    LoRAPack,
    WeightWithLoRA,
    attach_linear,
    attach_qkv,
    build_lora,
    lora_enabled,
)


class FakeSA(nn.Module):
    """Mirrors ``infinity/models/basic.py:SelfAttention``'s qkv access."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.mat_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        qkv = F.linear(input=x, weight=self.mat_qkv.weight, bias=None)
        q, k, v = qkv.chunk(3, dim=-1)
        return self.proj(torch.tanh(q * k + v))


class FakeBlock(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.sa = FakeSA(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        return x + self.sa(x) + self.ffn(x)


def _randomize(pack: LoRAPack, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pack.A.copy_(torch.randn(pack.A.shape, generator=gen) * 0.1)
        pack.B.copy_(torch.randn(pack.B.shape, generator=gen) * 0.1)


def test_delta_is_zero_at_init_and_output_is_bit_identical() -> None:
    torch.manual_seed(0)
    block = FakeBlock()
    x = torch.randn(2, 5, 32)
    base = block(x).detach().clone()

    packs = build_lora([block], rank=4, alpha=8)
    for pack in packs.values():
        assert pack.enabled
        assert torch.count_nonzero(pack.delta()) == 0

    assert torch.equal(block(x), base), "B=0 must reproduce the frozen forward exactly"


def test_disabled_returns_the_original_parameter_object() -> None:
    torch.manual_seed(0)
    block = FakeBlock()
    x = torch.randn(2, 3, 32)
    base = block(x).detach().clone()

    packs = build_lora([block], rank=4, alpha=8)
    for pack in packs.values():
        _randomize(pack)
    holder = block.sa.mat_qkv
    assert isinstance(holder, WeightWithLoRA)

    with lora_enabled(packs.values(), False):
        assert holder.weight is holder.base.weight
        assert torch.equal(block(x), base), "I frame must be bit-identical to base"
    # restored on exit
    assert holder.weight is not holder.base.weight


def test_gradients_reach_a_and_b() -> None:
    torch.manual_seed(0)
    block = FakeBlock()
    packs = build_lora([block], rank=4, alpha=8)
    # randomise so the delta is non-trivial
    for pack in packs.values():
        _randomize(pack)

    block(torch.randn(2, 4, 32)).sum().backward()
    for name, pack in packs.items():
        assert pack.A.grad is not None and pack.A.grad.abs().sum() > 0, name
        assert pack.B.grad is not None and pack.B.grad.abs().sum() > 0, name


def test_checkpoint_recompute_matches_the_plain_forward() -> None:
    """The whole reason for the weight-property design (see wavear/block.py)."""
    torch.manual_seed(0)

    def run(use_checkpoint: bool):
        torch.manual_seed(0)
        block = FakeBlock()
        packs = build_lora([block], rank=4, alpha=8)
        for pack in packs.values():
            _randomize(pack)
        x = torch.randn(2, 4, 32, requires_grad=True)
        if use_checkpoint:
            out = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        else:
            out = block(x)
        out.sum().backward()
        grads = {name: pack.A.grad.detach().clone() for name, pack in packs.items()}
        return out.detach().clone(), grads

    plain_out, plain_grads = run(False)
    ckpt_out, ckpt_grads = run(True)
    assert torch.allclose(plain_out, ckpt_out, atol=0, rtol=0)
    for name in plain_grads:
        assert torch.allclose(plain_grads[name], ckpt_grads[name], atol=1e-7), name


def test_build_lora_rejects_fused_mlp() -> None:
    block = FakeBlock()
    block.ffn.fused_mlp_func = object()  # the fused kernel reads .weight itself
    with pytest.raises(RuntimeError, match="fused_mlp"):
        build_lora([block], rank=4, alpha=8)


def test_attach_linear_keeps_the_base_forward_when_disabled() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(8, 8)
    x = torch.randn(3, 8)
    base = linear(x).detach().clone()
    pack = LoRAPack(8, 8, rank=2, alpha=4)
    attach_linear(linear, pack)
    _randomize(pack)
    with lora_enabled([pack], False):
        assert torch.equal(linear(x), base)
    assert not torch.equal(linear(x), base)


def test_attach_qkv_validates_shape() -> None:
    sa = FakeSA(16)
    with pytest.raises(ValueError, match="does not match"):
        attach_qkv(sa, LoRAPack(32, 32, rank=2, alpha=4))


def test_packs_are_named_per_block_for_save_load() -> None:
    block = FakeBlock()
    packs = build_lora([block, copy.deepcopy(block)], rank=2, alpha=4)
    assert set(packs) == {
        "b0_qkv", "b0_proj", "b0_ffn0", "b0_ffn2",
        "b1_qkv", "b1_proj", "b1_ffn0", "b1_ffn2",
    }
