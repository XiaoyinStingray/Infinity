"""Per-frame 2D VAE -> ``q_by_cell`` / ``bits_by_cell`` (PLAN §2.1, §2.9).

This mirrors ``BitwiseSelfCorrection.flip_requant``
(``infinity/models/bitwise_self_correction.py``) exactly, because the I-frame
acceptance is "forward is bit-identical to the frozen image codec": the same
residual down-sampling (``quantizer.z_interplote_down``), the same accumulation
at the last scale and the same up-sampling mode (``z_interplote_up``) are
reused instead of being approximated with bilinear/area.

Contract (INTERFACES §2):

```text
q[cell]    = (B, d, h_k, w_k)      quantized residual at the native scale
bits[cell] = (B, N_k, d_bits)      target bits, d_bits = vae_type (32)
codesum(k) = interp( sum_{k'<k} interp(q[k'], size_K), size_k )
```

Per-frame 2D VAE: the temporal axis never enters the VAE (PLAN §1 non-goals).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .grid import Cell, Grid

UP_MODE = "trilinear"
DOWN_MODE = "area"


@dataclass
class ClipCodes:
    """Everything the AR needs from the tokenizer, per cell."""

    q_by_cell: dict[Cell, torch.Tensor]
    bits_by_cell: dict[Cell, torch.Tensor]
    scale_schedule: tuple[tuple[int, int, int], ...]

    def q(self, cell: Cell) -> torch.Tensor:
        return self.q_by_cell[cell]

    def bits(self, cell: Cell) -> torch.Tensor:
        return self.bits_by_cell[cell]

    def describe(self) -> dict[str, object]:
        first = next(iter(self.q_by_cell.values()))
        return {
            "frames": len({t for _, t in self.q_by_cell}),
            "scales": len(self.scale_schedule),
            "d_vae": first.shape[1],
            "d_bits": next(iter(self.bits_by_cell.values())).shape[-1],
            "finest": self.scale_schedule[-1],
        }


def scale_schedule(grid: Grid) -> tuple[tuple[int, int, int], ...]:
    """``(1, h_k, w_k)`` per scale: per-frame 2D VAE, no temporal patchify."""
    return tuple((1, s.height, s.width) for s in grid.scales)


def _quantizer_modes(quantizer) -> tuple[str, str]:
    up = getattr(quantizer, "z_interplote_up", UP_MODE)
    down = getattr(quantizer, "z_interplote_down", DOWN_MODE)
    return up, down


def encode_frame(
    quantizer,
    raw_features: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...] | None = None,
    *,
    return_residuals: bool = False,
):
    """Quantize one frame's VAE features scale by scale.

    Args:
        quantizer: ``vae.quantizer``; ``quantizer.lfq(residual)`` must return
            ``(quantized, _, bit_indices, loss)`` with ``quantized`` shaped
            ``(B, d, 1, h, w)`` and ``bit_indices`` shaped ``(B, 1, h, w, d)``.
        raw_features: VAE encoder output, ``(B, d, h, w)`` or ``(B, d, 1, h, w)``.
        schedule: ``(t, h, w)`` per scale; required to know each scale's size.
        return_residuals: also return the **pre-quant** residual of each scale
            (``(B, d, 1, h, w)``), used by the BSQ entropy term (PLAN §2.2).

    Returns:
        ``(q_list, bits_list)`` in scale order; ``q`` is ``(B, d, h_k, w_k)``,
        ``bits`` is ``(B, h_k * w_k, d_bits)``.  With ``return_residuals`` a
        third list of per-scale residuals is appended.
    """
    if schedule is None:
        raise ValueError("schedule (per-scale (t, h, w)) is required")
    up, down = _quantizer_modes(quantizer)
    codes_out = raw_features.unsqueeze(2) if raw_features.dim() == 4 else raw_features
    last = schedule[-1]

    cum_var_input = 0
    q_list: list[torch.Tensor] = []
    bits_list: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    for si, size in enumerate(schedule):
        residual = codes_out - cum_var_input
        if si != len(schedule) - 1:
            residual = F.interpolate(residual, size=size, mode=down).contiguous()
        if return_residuals:
            residuals.append(residual)
        quantized, _, bit_indices, _ = quantizer.lfq(residual)
        q_list.append(quantized.squeeze(2))
        bits_list.append(bit_indices.reshape(bit_indices.shape[0], -1, bit_indices.shape[-1]))
        cum_var_input = cum_var_input + F.interpolate(quantized, size=last, mode=up).contiguous()
    if return_residuals:
        return q_list, bits_list, residuals
    return q_list, bits_list


def encode_clip(
    quantizer,
    raw_features_BTdhw: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    *,
    t0: int = 0,
) -> ClipCodes:
    """Quantize every frame of a clip and key the results by ``(k, t)``.

    ``raw_features_BTdhw`` is ``(B, T, d, h, w)`` -- the per-frame 2D VAE
    encoder output.  Frames are numbered ``t0 .. t0 + T - 1``.
    """
    if raw_features_BTdhw.ndim != 5:
        raise ValueError(
            "raw_features must be (B, T, d, h, w) for a clip, got "
            f"{tuple(raw_features_BTdhw.shape)}"
        )
    q_by_cell: dict[Cell, torch.Tensor] = {}
    bits_by_cell: dict[Cell, torch.Tensor] = {}
    for i in range(raw_features_BTdhw.shape[1]):
        q_list, bits_list = encode_frame(quantizer, raw_features_BTdhw[:, i], schedule)
        for k, (q, bits) in enumerate(zip(q_list, bits_list)):
            q_by_cell[(k, t0 + i)] = q
            bits_by_cell[(k, t0 + i)] = bits
    return ClipCodes(q_by_cell=q_by_cell, bits_by_cell=bits_by_cell, scale_schedule=schedule)


def codesum_at(
    q_by_cell: dict[Cell, torch.Tensor],
    grid: Grid,
    cell: Cell,
    cells,
    *,
    up_mode: str | None = None,
) -> torch.Tensor | None:
    """Code-sum of ``cells`` resampled to ``cell``'s scale (Infinity semantics).

    Accumulation happens at the finest scale, then the sum is resampled to the
    target scale -- exactly the two ``z_interplote_up`` calls of
    ``flip_requant``.  Returns ``None`` when ``cells`` is empty (the ``k = 0``
    slot, which is filled by the SOS).
    """
    cells = tuple(cells)
    if not cells:
        return None
    up = up_mode or UP_MODE
    k = cell[0]
    target = (grid.scale(k).height, grid.scale(k).width)
    last = grid.scales[-1]
    last_size = (last.height, last.width)

    total = None
    for src in cells:
        if src not in q_by_cell:
            raise KeyError(f"missing q for source cell {src}")
        q = q_by_cell[src]
        if q.shape[-2:] == last_size:
            upsampled = q
        else:
            upsampled = F.interpolate(
                q.unsqueeze(2), size=(1, *last_size), mode=up
            ).squeeze(2)
        total = upsampled if total is None else total + upsampled
    assert total is not None
    if total.shape[-2:] == target:
        return total
    return F.interpolate(total.unsqueeze(2), size=(1, *target), mode=up).squeeze(2)


def same_frame_cells(grid: Grid, cell: Cell) -> tuple[Cell, ...]:
    """Scales ``< k`` of the same frame: the only cells allowed in the input."""
    k, t = cell
    return tuple((k2, t) for k2 in range(k))


def ref_frame_cells(grid: Grid, k: int, t_ref: int) -> tuple[Cell, ...]:
    """Reference code-sum of frame ``t_ref``: scales ``<= k`` (PLAN §2.3)."""
    if not 0 <= k < grid.num_scales:
        raise IndexError(f"scale {k} out of range [0, {grid.num_scales})")
    return tuple((k2, t_ref) for k2 in range(k + 1))


def delta_bits(bits: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """r05: ``d = b XOR b_prev`` in float 0/1 space.

    ``bits`` / ``prev`` are ``(B, N, d_bits)`` float 0/1 (INTERFACES §2).  The
    stream carries ``d``; ``prev`` must be the *same* tensor the decoder will
    have (tx = decoded truth, suffix = generated), so callers pass it explicitly
    instead of re-deriving it from a different dict (PLAN_r05 I6).
    """
    if bits.shape != prev.shape:
        raise ValueError(
            f"delta_bits: bits {tuple(bits.shape)} vs prev {tuple(prev.shape)}"
        )
    return (bits != prev).to(bits.dtype)


def undelta_bits(delta: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """r05: ``b = b_prev XOR d`` -- bit-exact inverse of :func:`delta_bits`."""
    if delta.shape != prev.shape:
        raise ValueError(
            f"undelta_bits: d {tuple(delta.shape)} vs prev {tuple(prev.shape)}"
        )
    return (delta != prev).to(delta.dtype)


def bits_to_codes(
    quantizer,
    bits: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Rebuild one cell's ``q`` from its decoded bits (decoder side only).

    ``bits`` is ``(B, N_k, d_bits)`` -- the stored per-cell format of
    INTERFACES §2 -- and the result is ``(B, d, h_k, w_k)``, so the decoder
    never touches the encoder's tensors.
    """
    lfq = getattr(quantizer, "lfq", quantizer)
    batch, tokens, depth = bits.shape
    if tokens != height * width:
        raise ValueError(f"bits has {tokens} tokens, expected {height * width}")
    five_d = bits.reshape(batch, 1, height, width, depth)
    return lfq.indices_to_codes(five_d, label_type="bit_label").squeeze(2)


def check_clip_codes(codes: ClipCodes, grid: Grid) -> None:
    """Shape audit: every cell present, native scale, matching bit count."""
    for t in {t for _, t in codes.q_by_cell}:
        for k in range(grid.num_scales):
            cell = (k, t)
            if cell not in codes.q_by_cell:
                raise KeyError(f"missing q for {cell}")
            q = codes.q_by_cell[cell]
            h, w = grid.scale(k).height, grid.scale(k).width
            if tuple(q.shape[-2:]) != (h, w):
                raise ValueError(f"q{cell} has spatial {tuple(q.shape[-2:])}, expected {(h, w)}")
            bits = codes.bits_by_cell[cell]
            if bits.shape[1] != h * w:
                raise ValueError(f"bits{cell} has {bits.shape[1]} tokens, expected {h * w}")
