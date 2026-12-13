"""Outer forward of the v2 temporal AR.

Infinity's own ``forward`` is single-image: one SOS (``infinity.py:398``), a
RoPE cache indexed by a flat single-image schedule (``basic.py:96-108``) and
an assertion that the sequence is exactly the scale schedule
(``add_lvl_embeding_for_x_BLC``).  A multi-frame / window batch cannot go
through it, so this module owns the outer loop:

1. **assemble** one input slot per predicted token (``wavear/layout.py``),
   with the dense short/long streams and their roles (``DenseTemporal``);
2. **run the blocks** unchanged;
3. **apply the temporal adapter** at selected layers, between self-attention
   and FFN, through a forward hook on ``block.sa`` — no edit to ``infinity/``.

Adapter reference semantics (PLAN §2.4: "参考 cell 在同一层 l 的 hidden，只读，
不被 adapter 修改"):

* a reference reads the layer-``l`` hidden **before** this layer's adapter
  update, for every cell -- same frame or earlier frame;
* therefore caching a frame's pre-adapter layer-``l`` hidden is exactly what
  the fused multi-frame forward uses, and *fused forward == per-frame forward
  with cache*, bit for bit (up to float associativity);
* all adapter updates of a layer are computed from the same ``h`` and written
  back with one concatenate, which keeps autograd happy and avoids
  in-order aliasing.

That equivalence is what makes "train on W-frame windows, infer frame by
frame with a cache" (D2) sound, so it is covered by a unit test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn as nn

from .grid import Cell, Grid
from .ip import IPPlan
from .layout import VideoLayout
from .slots import Slot, ref_slots
from .temporal import DenseTemporal, RefKV, TemporalAdapter


# ----------------------------------------------------------------------
# input assembly
# ----------------------------------------------------------------------
@dataclass
class CellInput:
    """Pre-resampled code-sums of one cell (VAE space, native scale).

    ``ref_s`` / ``ref_l`` are r04's *per-scale* reference codes (``q_{k,t-1}`` /
    ``q_{k,t_long}``), **not** resampled: the code of cell ``(k,t)`` already
    lives on scale ``k``'s grid, so resampling would only replace the exact
    ``+-1/sqrt(d)`` handness by an interpolation.  ``corr`` is the coarse-layer
    change ``codesum(ref, k'<=k-1) - same`` -- zero, bit for bit, when the
    coarser codes of the two frames agree, which is what makes it a legal
    confidence signal at the decoder.
    """

    same: torch.Tensor | None = None
    short: torch.Tensor | None = None
    long: torch.Tensor | None = None
    extra: torch.Tensor | None = None  # lvl_embed[k] + E_time + E_type
    ref_s: torch.Tensor | None = None  # q_{k,t-1}   (native scale, no resample)
    ref_l: torch.Tensor | None = None  # q_{k,t_long}(native scale, no resample)
    corr: torch.Tensor | None = None  # coarse change, same shape as ref_s


def assemble_input(
    layout: VideoLayout,
    dense: DenseTemporal,
    inputs: dict[Cell, CellInput],
    *,
    embed: Callable[[torch.Tensor], torch.Tensor],
    sos: dict[int, torch.Tensor] | torch.Tensor,
) -> torch.Tensor:
    """Build ``x`` (B, L, C) in ``layout`` order.

    ``sos`` is the text-sos + ``pos_start`` (+ ``E_start`` on a P frame)
    feature of each frame: a single ``(B, N_0, C)`` tensor reused for every
    frame, or a ``{frame: tensor}`` mapping.
    """
    parts: list[torch.Tensor] = []
    for t in layout.frames:
        for k in range(layout.grid.num_scales):
            cell = (k, t)
            if cell not in inputs:
                raise KeyError(f"missing CellInput for {cell}")
            item = inputs[cell]
            frame_sos = sos[t] if isinstance(sos, dict) else sos
            x = dense(
                k,
                embed=embed,
                same=item.same,
                short=item.short,
                long=item.long,
                sos=frame_sos if k == 0 else None,
                extra=item.extra,
            )
            expected = layout.grid.cell_tokens(k)
            if x.shape[1] != expected:
                raise ValueError(
                    f"cell {cell} produced {x.shape[1]} tokens, expected {expected}"
                )
            parts.append(x)

    detail = {cell: tuple(part.shape) for cell, part in zip(layout.ranges, parts)}
    sos_shape = (
        {frame: tuple(value.shape) for frame, value in sos.items()}
        if isinstance(sos, dict)
        else tuple(getattr(sos, "shape", ()))
    )
    try:
        x = torch.cat(parts, dim=1)
    except RuntimeError as exc:
        raise RuntimeError(
            f"assemble_input: {exc}; per-cell shapes={detail}; sos={sos_shape}"
        ) from exc
    if x.shape[1] != layout.num_tokens:
        raise AssertionError(
            f"assembled {x.shape[1]} tokens, layout has {layout.num_tokens}"
        )
    return x


# ----------------------------------------------------------------------
# adapter application
# ----------------------------------------------------------------------
@dataclass
class AdapterStep:
    """What the adapters may read and which cells they update.

    Attributes:
        query_cells: cells updated at every adapter layer, in decode order.
        ref_slots: per query cell, its ordered reference slots.
        cache: ``layer -> cell -> (B, N, C)`` pre-adapter hidden of already
            processed frames (inference).  ``None`` for a fused forward.
        capture_cells: cells whose pre-adapter hidden is written to ``cache``
            (all cells of the frame that was just processed).
    """

    query_cells: tuple[Cell, ...]
    ref_slots: dict[Cell, tuple[Slot, ...]]
    cache: dict[int, dict[Cell, torch.Tensor]] | None = None
    capture_cells: tuple[Cell, ...] = ()
    capture_detach: bool = True  # False inside the training window (keep BPTT)
    rope: object | None = None  # FrameRope-like: apply(q, k, q_cell, kv_cells)

    @classmethod
    def for_frames(
        cls,
        grid: Grid,
        plan: IPPlan,
        layout: VideoLayout,
        frames: Iterable[int],
        geometry: str = "ben",
        cache: dict[int, dict[Cell, torch.Tensor]] | None = None,
        capture_cells: Iterable[Cell] | None = None,
    ) -> "AdapterStep":
        frames = tuple(frames)
        queries: list[Cell] = []
        slots: dict[Cell, tuple[Slot, ...]] = {}
        for t in frames:
            if plan.is_i(t):
                continue
            for k in range(grid.num_scales):
                cell = (k, t)
                s = ref_slots(grid, plan, cell, geometry=geometry)
                if s:
                    queries.append(cell)
                    slots[cell] = s
        return cls(
            query_cells=tuple(queries),
            ref_slots=slots,
            cache=cache,
            # capturing every cell of the frame costs layers x frames x the whole
            # frame hidden (~24 GiB at 32 layers / 17 frames); callers that know
            # the reference geometry can pass just the cells a later frame reads.
            capture_cells=tuple(capture_cells) if capture_cells is not None else tuple(layout.ranges),
        )


def _scatter(h: torch.Tensor, updates: list[tuple[slice, torch.Tensor]]) -> torch.Tensor:
    """Replace several token ranges of ``h`` at once (autograd-safe)."""
    if not updates:
        return h
    updates = sorted(updates, key=lambda item: item[0].start)
    parts: list[torch.Tensor] = []
    cursor = 0
    for sl, new in updates:
        if sl.start < cursor:
            raise AssertionError(f"overlapping adapter updates at {sl}")
        parts.append(h[:, cursor : sl.start])
        parts.append(new)
        cursor = sl.stop
    parts.append(h[:, cursor:])
    return torch.cat(parts, dim=1)


def apply_adapters(
    layer: int,
    h: torch.Tensor,
    step: AdapterStep,
    adapters: dict[int, TemporalAdapter],
    layout: VideoLayout,
) -> torch.Tensor:
    """Update the query cells of one layer; references read ``h`` as-is."""
    adapter = adapters.get(layer)
    if step is None:
        return h

    # capture the pre-adapter hidden first: references are "只读，不被 adapter
    # 修改" (PLAN §2.4), so the cache must never contain an updated value.
    if step.cache is not None and step.capture_cells:
        bucket = step.cache.setdefault(layer, {})
        for cell in step.capture_cells:
            hidden = h[:, layout.token_slice(cell)]
            bucket[cell] = hidden.detach() if step.capture_detach else hidden

    if adapter is None or not step.query_cells:
        return h

    updates: list[tuple[slice, torch.Tensor]] = []
    for cell in step.query_cells:
        refs: list[RefKV] = []
        for slot in step.ref_slots[cell]:
            # D2: refs *inside* the window keep their gradient; only the prefix
            # (I frame + frames before the window) is detached.  Checking the
            # cache first would silently truncate BPTT inside the window.
            if slot.cell in layout.ranges:
                hidden = h[:, layout.token_slice(slot.cell)]
            else:
                hidden = None
                if step.cache is not None:
                    hidden = step.cache.get(layer, {}).get(slot.cell)
                if hidden is None:
                    raise KeyError(
                        f"reference {slot.cell} of {cell} is neither in the window "
                        f"{layout.frames} nor in the adapter cache; run the prefix "
                        "frames through build_prefix_cache first (D2)"
                    )
            refs.append(RefKV(hidden=hidden, slot=slot))
        q = h[:, layout.token_slice(cell)]
        updates.append(
            (
                layout.token_slice(cell),
                adapter(q, refs, q_cell=cell, rope_fn=step.rope),
            )
        )
    return _scatter(h, updates)


def install_adapter_hooks(
    blocks: Iterable[nn.Module],
    adapters: dict[int, TemporalAdapter],
    step: AdapterStep,
    layout: VideoLayout,
) -> list:
    """Hook ``block.sa`` (or ``block.attn``) so the adapter runs after SA.

    Returns the hook handles; always remove them (or use the context manager
    :func:`adapter_hooks`) so the next forward does not reuse a stale step.
    """
    handles = []
    for layer, block in enumerate(blocks):
        if layer not in adapters:
            continue
        sa = getattr(block, "sa", None)
        if sa is None:
            sa = getattr(block, "attn", None)
        if sa is None:
            raise AttributeError(
                f"block {layer} exposes neither .sa nor .attn; cannot place the adapter"
            )

        def hook(module, inputs, output, layer=layer):  # noqa: ANN001
            return apply_adapters(layer, output, step, adapters, layout)

        handles.append(sa.register_forward_hook(hook))
    return handles


class adapter_hooks:  # noqa: N801 - context manager
    """``with adapter_hooks(...):`` install and always remove the hooks."""

    def __init__(self, blocks, adapters, step, layout) -> None:
        self._handles = None
        self.blocks = blocks
        self.adapters = adapters
        self.step = step
        self.layout = layout

    def __enter__(self):
        self._handles = install_adapter_hooks(
            self.blocks, self.adapters, self.step, self.layout
        )
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles or []:
            handle.remove()
        self._handles = None


def run_blocks(
    h: torch.Tensor,
    blocks: Iterable,
    *,
    step_fn: Callable | None = None,
    checkpoint_blocks: bool = False,
    stats: dict | None = None,
):
    """Run the block stack, optionally checkpointing each block.

    ``step_fn(block, h) -> h`` defaults to ``block(h)``; the Infinity wrapper
    passes a closure with the frozen kwargs.  Checkpointing is what makes a
    720p window fit in 80G: without it every layer keeps its activations.
    """
    step = step_fn or (lambda block, tensor: block(tensor))
    for block in blocks:
        if checkpoint_blocks and torch.is_grad_enabled() and h.requires_grad:
            h = torch.utils.checkpoint.checkpoint(step, block, h, use_reentrant=False)
            if stats is not None:
                stats["ckpt"] = stats.get("ckpt", 0) + 1
        else:
            h = step(block, h)
            if stats is not None:
                stats["plain"] = stats.get("plain", 0) + 1
    return h


def cell_hidden(h: torch.Tensor, layout: VideoLayout, cell: Cell) -> torch.Tensor:
    return h[:, layout.token_slice(cell)]


def stack_cells(
    h: torch.Tensor, layout: VideoLayout, cells: Iterable[Cell]
) -> torch.Tensor:
    """Concatenate the hidden of ``cells`` (native scale), for the head / loss."""
    return torch.cat([cell_hidden(h, layout, cell) for cell in cells], dim=1)
