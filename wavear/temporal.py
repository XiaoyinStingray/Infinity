"""Dense temporal residual + sparse temporal cross-attention adapter.

Two halves of the v2 mechanism (PLAN §2.3–§2.5):

``DenseTemporal``
    Per-scale zero-initialised gates on the reference code-sums:

    ``x = same + tanh(alpha_s[k]) * short + tanh(alpha_l[k]) * long``

    The addition happens in **VAE feature space**, before
    ``norm0_ve / word_embed`` (PLAN §2.3).  ``alpha = 0`` makes the output
    bit-identical to the frozen, frame-local input.

``TemporalAdapter``
    New q / k / v + role / Δk / Δt encoding + 2D RoPE + zero-initialised
    output gate γ (PLAN §2.4).  References are read-only: only the query
    side is updated, so causality is preserved.

Both modules are pure torch and run on CPU, so the "γ = 0 -> identity" and
"α = 0 -> identity" contracts are unit-tested without CUDA.

Attention geometry follows the pretrained self-attention: ``cos_attn=True``
L2-normalises q / k and uses a learned per-head scale (basic.py:281-285).
A raw ``q·k/sqrt(d)`` adapter would start with a very different logit scale
and saturate the softmax before γ has grown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid import Cell
from .slots import ROLES, Slot

ROLE_INDEX: dict[str, int] = {role: i for i, role in enumerate(ROLES)}


# ----------------------------------------------------------------------
# dense temporal residual
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# reference roles (one table shared by the dense streams and the adapter)
# ----------------------------------------------------------------------
class RefRoles(nn.Module):
    """The single ``E_role(short/long/anchor/spatial)`` table (PLAN §3).

    One table, four rows, shared by the dense streams and the adapter K, so a
    "short" reference means the same vector everywhere.  Zero-initialised: the
    role only enters through a gate that starts at 0.
    """

    SHORT = 0
    LONG = 1
    ANCHOR = 2
    SPATIAL = 3

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(ROLES), dim)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, role: str | int) -> torch.Tensor:
        index = ROLE_INDEX[role] if isinstance(role, str) else role
        return self.embedding.weight[index]


class DenseTemporal(nn.Module):
    """Gated short / long reference streams, feature-space output.

    Implements 补充 A (team, 2026-12-06): each dense stream carries **its own**
    role embedding and the role lives **inside** the gate, so ``g = 0`` makes
    the whole temporal contribution -- reference *and* role -- disappear and
    the input is bit-identical to frozen Infinity.

    ``nm0 = False`` (the 2B checkpoint): ``norm0_ve`` is ``Identity`` and
    ``word_embed`` is linear, so

    ```text
    x = embed(same)
      + g_s(k) * (embed(short) + e_short)
      + g_l(k) * (embed(long)  + e_long)
    ```

    ``nm0 = True``: a norm sits between the sum and the projection, so the
    addition must happen in VAE space and only the roles stay outside:

    ```text
    x = embed(same + g_s(k) * short + g_l(k) * long)
      + g_s(k) * e_short + g_l(k) * e_long
    ```

    ``embed`` is the *pretrained* ``word_embed(norm0_ve(.))``; pass it in so
    this module never owns (or duplicates) pretrained weights.
    """

    SHORT = RefRoles.SHORT
    LONG = RefRoles.LONG

    def __init__(
        self,
        num_scales: int,
        dim: int,
        *,
        nm0: bool = False,
        roles: RefRoles | None = None,
    ) -> None:
        super().__init__()
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        self.num_scales = num_scales
        self.dim = dim
        self.nm0 = nm0
        self.alpha_s = nn.Parameter(torch.zeros(num_scales))
        self.alpha_l = nn.Parameter(torch.zeros(num_scales))
        #: shared role table; the adapter should be given the same object
        self.roles = roles if roles is not None else RefRoles(dim)
        #: ``||gated ref|| / ||base||`` per scale, for PLAN §2.3 monitoring
        self.monitor = True
        self.last_ratio: dict[int, float] = {}

    def gate_short(self, k: int) -> torch.Tensor:
        return torch.tanh(self.alpha_s[k])

    def gate_long(self, k: int) -> torch.Tensor:
        return torch.tanh(self.alpha_l[k])

    def forward(
        self,
        k: int,
        *,
        embed=None,
        same: torch.Tensor | None = None,
        short: torch.Tensor | None = None,
        long: torch.Tensor | None = None,
        sos: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build one cell's input.

        Args:
            k: scale index.
            embed: ``(B, d, h, w) -> (B, N, C)``, i.e.
                ``word_embed(norm0_ve(x)).flatten(2).transpose(1, 2)``.
            same: coarser code-sum of the **same** frame (VAE space).
            short / long: reference code-sums resampled to this cell (VAE space).
            sos: ``(B, N_0, C)`` start-of-sequence feature; required when
                ``same`` is None (the ``k = 0`` cell).
            extra: ``lvl_embed[k] + E_time + E_type``, broadcastable to the output.
        """
        if not 0 <= k < self.num_scales:
            raise IndexError(f"scale {k} out of range [0, {self.num_scales})")
        g_s = torch.tanh(self.alpha_s[k])
        g_l = torch.tanh(self.alpha_l[k])
        e_short = self.roles("short")
        e_long = self.roles("long")

        if same is None:
            if sos is None:
                raise ValueError("k=0 cell needs `sos` (same is None)")
            base = sos
            delta = torch.zeros_like(sos)
            if short is not None:
                delta = delta + g_s * (_embed(embed, short) + e_short)
            if long is not None:
                delta = delta + g_l * (_embed(embed, long) + e_long)
        elif self.nm0:
            fused = same
            if short is not None:
                _check_same_shape(short, same, "short")
                fused = fused + g_s * short
            if long is not None:
                _check_same_shape(long, same, "long")
                fused = fused + g_l * long
            base = _embed(embed, fused)
            delta = torch.zeros_like(base)
            if short is not None:
                delta = delta + g_s * e_short
            if long is not None:
                delta = delta + g_l * e_long
        else:
            base = _embed(embed, same)
            delta = torch.zeros_like(base)
            if short is not None:
                _check_same_shape(short, same, "short")
                delta = delta + g_s * (_embed(embed, short) + e_short)
            if long is not None:
                _check_same_shape(long, same, "long")
                delta = delta + g_l * (_embed(embed, long) + e_long)

        out = base + delta
        if self.monitor:
            with torch.no_grad():
                ratio = delta.detach().norm() / (base.detach().norm() + 1e-8)
                self.last_ratio[k] = float(ratio)

        if extra is not None:
            out = out + extra
        return out

    def extra_repr(self) -> str:
        return f"num_scales={self.num_scales}, dim={self.dim}, nm0={self.nm0}"


def _embed(embed, x: torch.Tensor) -> torch.Tensor:
    if embed is None:
        raise ValueError("`embed` (word_embed(norm0_ve(.))) is required")
    out = embed(x)
    if out.ndim == 4:  # (B, C, H, W) -> (B, H*W, C)
        out = out.flatten(2).transpose(1, 2)
    return out


def _check_same_shape(x: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    if x.shape != ref.shape:
        raise ValueError(
            f"{name} reference must be resampled to the target cell shape "
            f"{tuple(ref.shape)}, got {tuple(x.shape)}"
        )


# ----------------------------------------------------------------------
# sparse temporal adapter
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class RefKV:
    """One reference cell's K/V input, produced by a previous layer."""

    hidden: torch.Tensor  # (B, N_ref, C)
    slot: Slot

    @property
    def count(self) -> int:
        return self.hidden.shape[1]


class TemporalAdapter(nn.Module):
    """Cross-attention from the current cell's tokens to a few reference cells."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        cos_attn: bool = True,
        max_dk: int = 12,
        max_dt: int,
        dropout: float = 0.0,
        roles: RefRoles | None = None,
        q_chunk: int = 128,
        per_token_gate: bool = False,
        gate_hidden: int | None = None,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}")
        if max_dt < 1:
            raise ValueError(f"max_dt must be >= 1, got {max_dt}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.cos_attn = cos_attn
        self.max_dk = max_dk
        self.max_dt = max_dt
        # Score memory is (B, H, N_q, N_kv).  At the finest cell N_q = 3600 and
        # the KV budget reaches ~12.6k tokens, so the softmax buffer alone was
        # 824 MiB on an already full card (Gate-1 OOM at 709 MiB free).  Chunking
        # over q is mathematically identical -- each query row only sees the same
        # k/v -- and 256 keeps that buffer at ~200 MiB.
        self.q_chunk = int(q_chunk)

        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        # NB: the output projection must NOT be zero-init.  γ is already 0, so a
        # zero ``proj`` would make dL/dγ = dL/dproj = 0 and the adapter would
        # never leave the identity.  Keep ``proj`` normal, gate with γ.
        nn.init.trunc_normal_(self.w_q.weight, std=0.02)
        nn.init.trunc_normal_(self.w_k.weight, std=0.02)
        nn.init.trunc_normal_(self.w_v.weight, std=0.02)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)

        self.scale_mul = nn.Parameter(torch.zeros(1, num_heads, 1, 1))
        self.roles = roles if roles is not None else RefRoles(dim)
        self.e_dk = nn.Embedding(2 * max_dk + 1, dim)
        self.b_dk = nn.Embedding(2 * max_dk + 1, num_heads)
        self.b_dt = nn.Embedding(max_dt + 1, num_heads)
        for emb in (self.e_dk, self.b_dk, self.b_dt):
            nn.init.zeros_(emb.weight)

        self.dropout = dropout
        self.gamma = nn.Parameter(torch.zeros(1))

        # r04 M3: per-token gate on the *additive* adapter output.  Kept
        # additive on purpose -- `h + g(A - h)` would shrink the residual
        # stream by (1-g)^32 at step 0 (0.07x at g=0.08) and break the warm
        # start; "copy" is M2's job, not the adapter's (PLAN_r04 §13-C4).
        self.per_token_gate = bool(per_token_gate)
        if self.per_token_gate:
            hidden = int(gate_hidden or max(dim // 4, 8))
            self.g_mlp = nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1)
            )
            nn.init.zeros_(self.g_mlp[-1].weight)
            nn.init.zeros_(self.g_mlp[-1].bias)
        else:
            self.g_mlp = None
        self.last_g: dict[str, float] = {}


    # ------------------------------------------------------------------
    def _dk_index(self, dk: int) -> int:
        if not -self.max_dk <= dk <= self.max_dk:
            raise ValueError(f"dk={dk} outside [-{self.max_dk}, {self.max_dk}]")
        return dk + self.max_dk

    def _dt_index(self, dt: int) -> int:
        if not 0 <= dt <= self.max_dt:
            raise ValueError(f"dt={dt} outside [0, {self.max_dt}]")
        return dt

    def forward(
        self,
        hidden: torch.Tensor,
        refs: list[RefKV] | tuple[RefKV, ...],
        *,
        q_cell: Cell | None = None,
        rope_fn=None,
    ) -> torch.Tensor:
        """Return ``hidden + gamma * Attn(hidden, refs)``.

        Args:
            hidden: ``(B, N_q, C)`` current cell's tokens at this layer.
            refs: reference cells, read-only.  Their order is the KV order.
            q_cell: the query cell, passed to ``rope_fn``.
            rope_fn: ``(q, k, q_cell, kv_cells) -> (q, k)`` applying the
                checkpoint's 2D RoPE with each cell's own spatial positions.
                ``None`` is a no-op (unit tests only).
        """
        if not refs:
            return hidden
        batch, n_q, channels = hidden.shape
        if channels != self.dim:
            raise ValueError(f"hidden has {channels} channels, expected {self.dim}")

        ref_hidden = torch.cat([ref.hidden for ref in refs], dim=1)
        n_kv = ref_hidden.shape[1]
        if ref_hidden.shape[0] != batch:
            raise ValueError(
                f"reference batch {ref_hidden.shape[0]} != query batch {batch}"
            )

        dtype = hidden.dtype
        q = self.w_q(hidden.float()).view(batch, n_q, self.num_heads, self.head_dim)
        k = self.w_k(ref_hidden.float()).view(batch, n_kv, self.num_heads, self.head_dim)
        v = self.w_v(ref_hidden.float()).view(batch, n_kv, self.num_heads, self.head_dim)

        # role / Δk are added to K in feature space, one embedding per ref cell
        e_role = torch.cat(
            [
                self.roles(ref.slot.role).expand(ref.count, -1)
                for ref in refs
            ],
            dim=0,
        )
        e_dk = torch.cat(
            [
                self.e_dk.weight[self._dk_index(ref.slot.dk)].expand(ref.count, -1)
                for ref in refs
            ],
            dim=0,
        )
        k = k + (e_role + e_dk).float().view(1, n_kv, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)  # (B, H, N_q, head_dim)
        k = k.transpose(1, 2)  # (B, H, N_kv, head_dim)
        v = v.to(dtype).transpose(1, 2)

        if self.cos_attn:
            scale_mul = self.scale_mul.clamp_max(10.0).exp()  # (1, H, 1, 1)
            q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul)
            k = F.normalize(k, dim=-1, eps=1e-12)

        if rope_fn is not None:
            if q_cell is None:
                raise ValueError("rope_fn requires q_cell")
            q, k = rope_fn(q, k, q_cell, tuple(ref.slot.cell for ref in refs))

        b_dk = torch.cat(
            [
                self.b_dk.weight[self._dk_index(ref.slot.dk)].expand(ref.count, -1)
                for ref in refs
            ],
            dim=0,
        )
        b_dt = torch.cat(
            [
                self.b_dt.weight[self._dt_index(ref.slot.dt)].expand(ref.count, -1)
                for ref in refs
            ],
            dim=0,
        )
        bias = (b_dk + b_dt).float().t().view(1, self.num_heads, 1, n_kv)

        chunk = max(1, int(self.q_chunk))
        outs = []
        for start in range(0, n_q, chunk):
            q_c = q[:, :, start : start + chunk]
            logits = torch.einsum("bhqd,bhkd->bhqk", q_c, k) * self.scale + bias
            attn = torch.softmax(logits, dim=-1)
            if self.dropout:
                attn = F.dropout(attn, p=self.dropout, training=self.training)
            outs.append(torch.einsum("bhqk,bhkd->bqhd", attn, v))
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        out = out.reshape(batch, n_q, channels).to(dtype)
        delta = self.proj(out.float()).to(dtype)
        if self.g_mlp is not None:
            g = self.gamma.to(dtype) * (
                1.0 + torch.tanh(self.g_mlp(hidden.float())).to(dtype)
            )
            with torch.no_grad():
                flat = g.detach().float().flatten()
                if flat.numel() > 4096:  # quantile is O(n log n) and unsampled is huge
                    flat = flat[:: max(1, flat.numel() // 4096)]
                self.last_g = {
                    "g_p10": float(torch.quantile(flat, 0.1)),
                    "g_p50": float(torch.quantile(flat, 0.5)),
                    "g_p90": float(torch.quantile(flat, 0.9)),
                }
            return hidden + g * delta
        return hidden + self.gamma.to(dtype) * delta

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.num_heads}, cos_attn={self.cos_attn}, "
            f"max_dk={self.max_dk}, max_dt={self.max_dt}"
        )


def refs_from_slots(
    hidden_by_cell: dict[Cell, torch.Tensor],
    slots: tuple[Slot, ...],
) -> list[RefKV]:
    """Pair the cached hidden of each reference cell with its slot metadata."""
    out: list[RefKV] = []
    for slot in slots:
        if slot.cell not in hidden_by_cell:
            raise KeyError(f"missing cached hidden for reference cell {slot.cell}")
        out.append(RefKV(hidden=hidden_by_cell[slot.cell], slot=slot))
    return out
