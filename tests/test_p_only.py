"""P-only plumbing of ``TemporalInfinity`` (PLAN_r03 §2.2-§2.4).

No CUDA / no 2B here: the helpers are tested on their own, plus a stub object
for ``p_frame_for`` / ``_logits``.  The end-to-end bit-identity test runs on the
cluster (``wavear/pbs/r03_preflight.sh``), but if the building blocks below are
wrong it cannot pass by accident.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from wavear.infinity_trunk import TemporalInfinity, build_input_adapter
from wavear.ip import IPPlan


def _plan(frames: int = 4, i_period: int = 33) -> IPPlan:
    return IPPlan(frames=frames, num_scales=3, k_tx=1, i_period=i_period)


def test_input_adapter_is_identity_at_init() -> None:
    mlp = build_input_adapter(dim=32)
    x = torch.randn(2, 7, 32)
    assert torch.equal(x + mlp(x), x), "zero-init last layer must give an exact identity"
    assert mlp[0].weight.abs().sum() > 0, "the hidden layer keeps its kaiming init"


def test_input_adapter_is_identity_at_init_with_custom_width() -> None:
    mlp = build_input_adapter(dim=16, hidden=8)
    assert mlp[0].out_features == 8
    x = torch.randn(1, 3, 16)
    assert torch.equal(x + mlp(x), x)


def test_input_adapter_gradients_follow_the_zero_init_rule() -> None:
    """W2 = 0 means step 1 trains W2 only; W1 starts moving on step 2."""
    mlp = build_input_adapter(dim=8)
    x = torch.randn(1, 4, 8, requires_grad=True)
    (x + mlp(x)).sum().backward()
    assert mlp[-1].weight.grad is not None and mlp[-1].weight.grad.abs().sum() > 0
    assert mlp[0].weight.grad is None or mlp[0].weight.grad.abs().sum() == 0

    # after one naive step W2 != 0, so the hidden layer starts receiving gradient
    with torch.no_grad():
        mlp[-1].weight.add_(0.1)
    mlp.zero_grad(set_to_none=True)
    (x + mlp(x)).sum().backward()
    assert mlp[0].weight.grad is not None and mlp[0].weight.grad.abs().sum() > 0


def _stub(plan: IPPlan) -> TemporalInfinity:
    """A TemporalInfinity without __init__ (no 2B): only the helpers are used."""
    stub = TemporalInfinity.__new__(TemporalInfinity)
    nn.Module.__init__(stub)
    stub.plan = plan
    stub.checkpoint_blocks = False
    stub.input_adapter = None
    return stub


def test_p_frame_for_is_false_for_the_i_frame_and_true_for_p() -> None:
    stub = _stub(_plan(frames=4))
    assert stub.p_frame_for(SimpleNamespace(frames=(0,))) is False
    assert stub.p_frame_for(SimpleNamespace(frames=(1,))) is True
    assert stub.p_frame_for(SimpleNamespace(frames=(2, 3))) is True


def test_p_frame_for_rejects_mixed_layouts() -> None:
    stub = _stub(_plan(frames=4))
    with pytest.raises(ValueError, match="mixed I/P layout"):
        stub.p_frame_for(SimpleNamespace(frames=(0, 1)))


class _CondNorm(nn.Module):
    """Stand-in for ``AdaLNBeforeHead``: (h, cond) -> h."""

    def forward(self, h, cond):
        return h + cond.mean() * 0


class _FakeModel(nn.Module):
    """``get_logits`` as ``head(head_nm(h, cond))`` with the fp32 wrapper."""

    def __init__(self, dim: int = 8, vocab: int = 4):
        super().__init__()
        self.head_nm = _CondNorm()
        self.head = nn.Linear(dim, vocab)

    def get_logits(self, h, cond):
        with torch.amp.autocast("cuda", enabled=False):
            return self.head(self.head_nm(h.float(), cond.float()))


def test_p_head_is_a_bit_identical_copy_and_only_used_for_p_frames() -> None:
    model = _FakeModel()
    stub = _stub(_plan())
    stub.model = model
    stub.p_head = nn.Linear(8, 4)
    stub.p_head.load_state_dict(model.head.state_dict())

    h = torch.randn(1, 5, 8)
    cond = torch.zeros(1, 4)

    base = model.get_logits(h, cond)
    assert torch.equal(stub._logits(h, cond, p_frame=False), base)
    # a fresh copy must reproduce the base head exactly (PLAN §2.4: init from base)
    assert torch.equal(stub._logits(h, cond, p_frame=True), base)

    with torch.no_grad():
        stub.p_head.weight.add_(0.5)
    assert not torch.equal(stub._logits(h, cond, p_frame=True), base)
    assert torch.equal(stub._logits(h, cond, p_frame=False), base), (
        "the I frame must keep using the frozen base head"
    )


def test_p_head_gradients_flow_only_through_the_copy() -> None:
    model = _FakeModel()
    stub = _stub(_plan())
    stub.model = model
    stub.p_head = nn.Linear(8, 4)
    stub.p_head.load_state_dict(model.head.state_dict())
    for param in model.parameters():
        param.requires_grad_(False)

    stub._logits(torch.randn(1, 3, 8), torch.zeros(1, 4), p_frame=True).sum().backward()
    assert stub.p_head.weight.grad is not None
    assert stub.p_head.weight.grad.abs().sum() > 0


def test_needed_prefix_cells_is_a_small_subset() -> None:
    """The window reads the I frame + a few KV cells, not every prefix cell."""
    from wavear.grid import Grid, Scale

    grid = Grid(scales=tuple(Scale(i, i + 2, i + 2) for i in range(5)), frames=8)
    plan = IPPlan(frames=8, num_scales=grid.num_scales, k_tx=2)
    stub = TemporalInfinity.__new__(TemporalInfinity)
    nn.Module.__init__(stub)
    stub.grid, stub.plan, stub.geometry = grid, plan, "ben"

    needed = stub.needed_prefix_cells(4)
    assert needed, "the adapter always reads something"
    # same-frame (spatial) slots point at the window frame itself; everything else
    # is a prefix frame
    assert all(cell[1] <= 4 for cell in needed), needed
    assert len(needed) <= 16, f"KV budget blew up: {len(needed)} cells"
    assert any(cell[1] == 0 for cell in needed), "the I frame is always a reference"
    # the full cache of one prefix frame is 5 cells x 5 frames = 25 -> we keep ~14
    assert len(needed) < 25
