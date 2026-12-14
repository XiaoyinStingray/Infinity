"""Distortion losses on the code-sum (``PLAN_r03`` §4.2/§4.3).

The decoder reconstructs a frame from ``x = Σ_k up(q_k)`` at the finest scale
(Infinity's ``flip_requant``).  ``L_rec`` therefore compares the *decoder input*
built from the model's own codes against the one built from the ground-truth
codes -- no VAE decode, zero extra forwards.

Straight-through bits
---------------------
The codec's decoder path is ``bits -> bits_to_codes -> l2norm -> project_out``
(``multiscale_bsq.py:529-577``).  For BSQ ``codebook_scale = 1/sqrt(d)`` and the
hard codes are ±1/sqrt(d), so ``l2norm`` is a numerical no-op on the hard path
and ``l2norm(2p-1)`` would divide by ~0 for ``p ≈ 0.5``.  So:

* forward: the *hard* codes, computed by ``lfq.indices_to_codes`` (bit-identical
  to what the decoder receives);
* backward: the *soft* codes ``project_out((2p-1) * codebook_scale)``, i.e. the
  same expression **without** the l2norm.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import torch
import torch.nn.functional as F

from .grid import Cell, Grid
from .ip import IPPlan
from .token import codesum_at


def _codes_from_bit_values(
    lfq,
    values: torch.Tensor,
    height: int,
    width: int,
    *,
    normalize: bool,
) -> torch.Tensor:
    """Mirror ``BSQ.indices_to_codes`` layout for continuous bit values.

    ``values`` is ``(B, h*w, d)`` in code units (already multiplied by
    ``codebook_scale``); the result is ``(B, dim, h, w)`` like ``q``.
    """
    batch, tokens, depth = values.shape
    if tokens != height * width:
        raise ValueError(f"{tokens} tokens, expected {height * width}")
    x = values.reshape(batch, 1, height, width, depth)
    if normalize:
        x = F.normalize(x, dim=-1)
    x = lfq.project_out(x)
    channel_first = getattr(lfq, "channel_first", None)
    should_transpose = True if channel_first is None else bool(channel_first)
    if should_transpose:
        # 'b ... d -> b d ...' with ... == (c, h, w); c is 1 for bit_label
        x = x.permute(0, 4, 1, 2, 3)
    return x.squeeze(2)


def st_codes_from_logits(
    lfq,
    logits: torch.Tensor,
    height: int,
    width: int,
    *,
    b_prev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Codes for one cell: hard forward, soft backward (``(B, dim, h, w)``).

    ``lfq`` may be the VAE's ``MultiScaleBSQ`` wrapper; the bit helpers live on
    its inner ``.lfq`` (same resolution as ``wavear.token.bits_to_codes``).

    ``b_prev`` (r05): the logits predict ``p(d)``, so the codes must be built
    from ``b = b_prev XOR d``, not from ``p`` directly.  Hard: ``b_prev != d_hat``;
    soft (straight-through): ``p_b = b_prev(1-p) + (1-b_prev)p``.  Dropping this
    keeps training "healthy" while optimising the wrong reconstruction target
    (PLAN_r05 §4.2.1 / G7).
    """
    lfq = getattr(lfq, "lfq", lfq)
    batch, tokens, twice = logits.shape
    depth = twice // 2
    probs = logits.float().reshape(batch, tokens, depth, 2).softmax(dim=-1)
    p1 = probs[..., 1]
    scale = float(getattr(lfq, "codebook_scale", 1.0))

    if b_prev is None:
        soft_bits = p1
        hard_bits = (p1 > 0.5).to(torch.float32)
    else:
        prev = b_prev.to(p1.dtype)
        if prev.shape != p1.shape:
            raise ValueError(
                f"b_prev shape {tuple(prev.shape)} != p1 {tuple(p1.shape)}"
            )
        soft_bits = prev * (1.0 - p1) + (1.0 - prev) * p1
        hard_bits = (prev != (p1 > 0.5).to(p1.dtype)).to(torch.float32)

    soft = _codes_from_bit_values(
        lfq, (2.0 * soft_bits - 1.0) * scale, height, width, normalize=False
    )
    with torch.no_grad():
        bits = hard_bits
        # exactly what the decoder gets (INTERFACES §2: bits -> q)
        hard = lfq.indices_to_codes(
            bits.reshape(batch, 1, height, width, depth), label_type="bit_label"
        ).squeeze(2)
    return hard + (soft - soft.detach())


def suffix_cells(
    grid: Grid, plan: IPPlan, k_tx: int, frames: Iterable[int]
) -> tuple[Cell, ...]:
    """Cells the decoder must generate (``k >= k_tx`` on P frames of the window)."""
    out: list[Cell] = []
    for t in frames:
        if plan.is_i(t):
            continue
        out.extend((k, t) for k in range(k_tx, grid.num_scales))
    return tuple(out)


def codes_from_logits(
    lfq,
    logits: torch.Tensor,
    layout,
    cells: Iterable[Cell],
    *,
    b_prev: Mapping[Cell, torch.Tensor] | None = None,
) -> dict[Cell, torch.Tensor]:
    """Per-cell ST codes for ``cells`` (slices, no extra forward).

    ``b_prev`` (r05) supplies the previous frame's absolute bits per cell so the
    straight-through can go through XOR; ``None`` reproduces the r03 behaviour.
    """
    out: dict[Cell, torch.Tensor] = {}
    for cell in cells:
        scale = layout.grid.scale(cell[0])
        prev = None if b_prev is None else b_prev.get(cell)
        if b_prev is not None and prev is None:
            raise KeyError(f"codes_from_logits: no b_prev for {cell}")
        out[cell] = st_codes_from_logits(
            lfq,
            logits[:, layout.token_slice(cell)],
            scale.height,
            scale.width,
            b_prev=prev,
        )
    return out


def _code_sum(q_by_cell: Mapping[Cell, torch.Tensor], grid: Grid, t: int) -> torch.Tensor:
    cells = tuple((k, t) for k in range(grid.num_scales))
    total = codesum_at(dict(q_by_cell), grid, (grid.num_scales - 1, t), cells)
    if total is None:
        raise RuntimeError(f"empty code-sum for frame {t}")
    return total


def code_sums(
    q_by_cell: Mapping[Cell, torch.Tensor],
    grid: Grid,
    frames: Iterable[int],
    generated: Mapping[Cell, torch.Tensor],
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """``{t: (x_hat, x_gt)}`` at the finest scale, generated cells from the model."""
    mixed = dict(q_by_cell)
    mixed.update(generated)
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for t in frames:
        out[t] = (_code_sum(mixed, grid, t), _code_sum(q_by_cell, grid, t))
    return out


def reconstruction_loss(sums: Mapping[int, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor | None:
    if not sums:
        return None
    parts = [(hat - gt).abs().mean() for hat, gt in sums.values()]
    return torch.stack(parts).mean()


def temporal_loss(
    sums: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    frames: Iterable[int],
) -> torch.Tensor | None:
    """``|Δx_hat − Δx_gt|`` on consecutive P frames of the window (PLAN §4.3).

    The first frame of the window pairs with ``t-1``; when that frame is outside
    the window (prefix) its *GT* code-sum is used, exactly as the plan says.
    """
    parts = []
    ordered = sorted(frames)
    for previous, current in zip(ordered, ordered[1:]):
        if current - previous != 1:
            continue
        if current not in sums or previous not in sums:
            continue
        hat_t, gt_t = sums[current]
        hat_p, gt_p = sums[previous]
        parts.append(((hat_t - hat_p) - (gt_t - gt_p)).abs().mean())
    if not parts:
        return None
    return torch.stack(parts).mean()
