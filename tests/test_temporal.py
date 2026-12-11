"""Unit tests for the v2 temporal modules (PLAN §2.3–§2.5).

The two contracts that must hold on day one:

* ``alpha = 0`` -> ``DenseTemporal`` output is bit-identical to the frozen
  frame-local input (PLAN §2.3 "初始化时 x 逐位等于 Frozen Infinity 的输入");
* ``gamma = 0`` -> ``TemporalAdapter`` output is bit-identical to its input
  (PLAN §2.4 "输出门 γ_l 零初始化").

Plus the failure mode that is easy to miss: a zero gate *and* a zero output
projection has zero gradient on both, so the adapter would never wake up.
"""

from __future__ import annotations

import pytest
import torch

from wavear.slots import Slot
from wavear.temporal import (
    DenseTemporal,
    RefKV,
    RefRoles,
    TemporalAdapter,
    refs_from_slots,
)


def make_refs(counts=(3, 5), dim=8, batch=2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    specs = (
        ((2, 3), "short", 0, 1),
        ((1, 2), "spatial", -1, 0),
    )
    refs = []
    for count, (cell, role, dk, dt) in zip(counts, specs):
        hidden = torch.randn(batch, count, dim, generator=gen)
        refs.append(RefKV(hidden=hidden, slot=Slot(cell=cell, role=role, dk=dk, dt=dt)))
    return refs


# ----------------------------------------------------------------------
# dense temporal residual (补充 A)
# ----------------------------------------------------------------------
def _embed_linear(d_in: int = 4, d_out: int = 8) -> torch.nn.Module:
    """Mimics ``word_embed(norm0_ve(x))`` on ``(B, d, H, W)`` latent tensors."""

    class Embed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.lin = torch.nn.Linear(d_in, d_out)
            self.lin.weight.data.normal_(std=0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,d,H,W)->(B,C,H,W)
            return self.lin(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    return Embed()


def _as_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2) if x.ndim == 4 else x


def test_dense_identity_at_init() -> None:
    embed = _embed_linear()
    dense = DenseTemporal(num_scales=4, dim=8)
    same = torch.randn(2, 4, 5, 7)
    short = torch.randn(2, 4, 5, 7)
    long = torch.randn(2, 4, 5, 7)
    out = dense(2, embed=embed, same=same, short=short, long=long)
    assert torch.equal(out, _as_tokens(embed(same)))
    assert torch.all(dense.alpha_s == 0) and torch.all(dense.alpha_l == 0)
    assert torch.all(dense.roles.embedding.weight == 0)


def test_dense_k0_is_the_sos() -> None:
    embed = _embed_linear()
    dense = DenseTemporal(num_scales=3, dim=8)
    sos = torch.randn(2, 1, 8)
    short = torch.randn(2, 4, 1, 1)
    out = dense(0, embed=embed, sos=sos, short=short)
    assert out.shape == (2, 1, 8)
    assert torch.equal(out, sos), "g=0 must leave the SOS untouched"


def test_dense_role_is_inside_the_gate() -> None:
    """补充 A: g=0 hides the reference *and* its role embedding."""
    embed = _embed_linear()
    dense = DenseTemporal(num_scales=3, dim=8)
    with torch.no_grad():
        dense.roles.embedding.weight.normal_()  # roles are non-zero, gates are still 0
    same = torch.randn(1, 4, 2, 2)
    short = torch.randn(1, 4, 2, 2)
    long = torch.randn(1, 4, 2, 2)
    out = dense(1, embed=embed, same=same, short=short, long=long)
    assert torch.equal(out, _as_tokens(embed(same)))

    with torch.no_grad():
        dense.alpha_s[1] = 1.0
        dense.alpha_l[1] = -0.5
    out = dense(1, embed=embed, same=same, short=short, long=long)
    g_s = torch.tanh(torch.tensor(1.0))
    g_l = torch.tanh(torch.tensor(-0.5))
    expected = (
        _as_tokens(embed(same))
        + g_s * (_as_tokens(embed(short)) + dense.roles("short"))
        + g_l * (_as_tokens(embed(long)) + dense.roles("long"))
    )
    assert torch.allclose(out, expected, atol=1e-6)


def test_dense_nm0_path_fuses_before_the_projection() -> None:
    embed = _embed_linear()
    dense = DenseTemporal(num_scales=3, dim=8, nm0=True)
    with torch.no_grad():
        dense.roles.embedding.weight.normal_()
        dense.alpha_s[1] = 0.5
        dense.alpha_l[1] = 0.25
    same = torch.randn(1, 4, 2, 2)
    short = torch.randn(1, 4, 2, 2)
    long = torch.randn(1, 4, 2, 2)
    out = dense(1, embed=embed, same=same, short=short, long=long)
    g_s = torch.tanh(torch.tensor(0.5))
    g_l = torch.tanh(torch.tensor(0.25))
    expected = _as_tokens(embed(same + g_s * short + g_l * long))
    expected = (
        expected
        + g_s * dense.roles("short")
        + g_l * dense.roles("long")
    )
    assert torch.allclose(out, expected, atol=1e-6)


def test_dense_extra_and_errors() -> None:
    embed = _embed_linear()
    dense = DenseTemporal(num_scales=2, dim=8)
    same = torch.zeros(1, 4, 2, 2)
    extra = torch.ones(1, 1, 8)
    out = dense(0, embed=embed, same=same, extra=extra)
    assert torch.allclose(out, _as_tokens(embed(same)) + extra)
    with pytest.raises(ValueError):
        dense(0, embed=embed, same=same, short=torch.zeros(1, 4, 3, 2))
    with pytest.raises(IndexError):
        dense(5, embed=embed, same=same)
    with pytest.raises(ValueError):
        dense(0, embed=embed)  # k=0 without sos


# ----------------------------------------------------------------------
# temporal adapter
# ----------------------------------------------------------------------
def test_adapter_identity_at_init() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    hidden = torch.randn(2, 5, 8)
    refs = make_refs()
    out = adapter(hidden, refs)
    assert torch.equal(out, hidden), "gamma=0 must be an exact no-op"
    assert float(adapter.gamma.detach()) == 0.0
    for emb in (adapter.e_dk, adapter.b_dk, adapter.b_dt):
        assert torch.all(emb.weight == 0), f"{emb} must be zero-initialised"
    assert torch.all(adapter.roles.embedding.weight == 0)
    assert torch.all(adapter.scale_mul == 0)


def test_gamma_receives_gradient_at_init() -> None:
    """A zero gate must still get gradient, otherwise it never leaves 0."""
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    out = adapter(hidden, make_refs())
    out.sum().backward()
    assert adapter.gamma.grad is not None
    assert adapter.gamma.grad.abs().item() > 0
    # at gamma=0 the q/k/v path is multiplied by 0, so it is expected to be cold
    assert torch.all(adapter.w_q.weight.grad == 0)


def test_adapter_changes_output_when_gamma_opens() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)
    hidden = torch.randn(2, 5, 8)
    out = adapter(hidden, make_refs())
    assert not torch.equal(out, hidden)
    assert torch.isfinite(out).all()


def test_role_and_dt_affect_the_output() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)
        adapter.roles.embedding.weight.normal_()
        adapter.b_dt.weight.normal_()
    hidden = torch.randn(2, 5, 8)
    short_refs = make_refs()
    other = make_refs()
    switched = [other[0], other[1]]
    switched[0] = RefKV(
        hidden=other[0].hidden,
        slot=Slot(cell=other[0].slot.cell, role="long", dk=0, dt=4),
    )
    a = adapter(hidden, short_refs)
    b = adapter(hidden, switched)
    assert not torch.allclose(a, b)


def test_adapter_empty_refs_is_identity() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    hidden = torch.randn(1, 3, 8)
    assert torch.equal(adapter(hidden, []), hidden)


def test_adapter_rejects_bad_dk() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32, max_dk=2)
    hidden = torch.randn(1, 2, 8)
    refs = [
        RefKV(
            hidden=torch.randn(1, 2, 8),
            slot=Slot(cell=(3, 1), role="short", dk=3, dt=1),
        )
    ]
    with pytest.raises(ValueError):
        adapter(hidden, refs)


def test_adapter_rejects_batch_mismatch() -> None:
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    hidden = torch.randn(1, 2, 8)
    refs = [RefKV(hidden=torch.randn(2, 2, 8), slot=Slot(cell=(1, 1), role="short", dk=-1, dt=1))]
    with pytest.raises(ValueError):
        adapter(hidden, refs)


def test_refs_from_slots_pairs_cache() -> None:
    slots = (
        Slot(cell=(1, 2), role="short", dk=0, dt=1),
        Slot(cell=(0, 2), role="spatial", dk=-1, dt=0),
    )
    cache = {(1, 2): torch.zeros(1, 4, 8), (0, 2): torch.zeros(1, 1, 8)}
    refs = refs_from_slots(cache, slots)
    assert [ref.slot.cell for ref in refs] == [(1, 2), (0, 2)]
    assert sum(ref.count for ref in refs) == 5
    with pytest.raises(KeyError):
        refs_from_slots({}, slots)


def test_dense_and_adapter_share_one_role_table() -> None:
    """PLAN §3: ``E_role`` is a single 4-row table used by both consumers."""
    roles = RefRoles(8)
    dense = DenseTemporal(num_scales=2, dim=8, roles=roles)
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32, roles=roles)
    assert dense.roles is adapter.roles
    with torch.no_grad():
        roles.embedding.weight.normal_()
    assert torch.equal(dense.roles("short"), adapter.roles("short"))
    assert not torch.equal(roles("short"), roles("long"))
    assert roles.embedding.weight.shape == (4, 8)


def test_adapter_q_chunking_is_exactly_equal() -> None:
    """Chunking bounds the (H, N_q, N_kv) score buffer; the math must not change."""
    from types import SimpleNamespace

    import torch

    from wavear.temporal import RefKV, TemporalAdapter
    from wavear.slots import Slot

    torch.manual_seed(0)
    dim, heads, n_q, n_kv = 16, 4, 7, 5
    roles = None
    a = TemporalAdapter(dim, heads, max_dt=4, q_chunk=64)
    b = TemporalAdapter(dim, heads, max_dt=4, q_chunk=2)
    b.load_state_dict(a.state_dict())

    hidden = torch.randn(1, n_q, dim)
    ref_hidden = torch.randn(1, n_kv, dim)
    slot = Slot(cell=(0, 0), role="short", dk=0, dt=1)
    refs = [RefKV(hidden=ref_hidden, slot=slot)]

    out_a = a(hidden, refs, q_cell=(0, 1))
    out_b = b(hidden, refs, q_cell=(0, 1))
    assert torch.equal(out_a, out_b)
