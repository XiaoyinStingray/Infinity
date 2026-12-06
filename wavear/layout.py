"""Token layout of the multi-frame AR sequence.

Infinity's convention (``infinity.py:398`` + ``trainer.py:184``) is one token
per predicted token: the sequence is

```text
[sos (fills cell (0, t)), cell (1, t), ..., cell (K-1, t)]   per frame
```

so **logits at position i predict cell i** — there is no shift.  Cell 0's
input slot is the start-of-sequence embedding (text sos + ``pos_start``, plus
``E_start`` and the gated references on a P frame, PLAN §2.3).

This module owns the offsets.  Every downstream user (input assembly, mask,
adapter segment lookup, loss, RoPE index) must go through it, because an
off-by-one here is silent: shapes still match, the loss still goes down.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .grid import Cell, Grid
from .ip import IPPlan


@dataclass(frozen=True)
class VideoLayout:
    """Flat token layout of ``frames`` frames, frame-major and scale-major."""

    grid: Grid
    frames: tuple[int, ...]
    ranges: dict[Cell, slice]
    token_frame: tuple[int, ...]
    token_scale: tuple[int, ...]
    tokens_per_frame: int

    @classmethod
    def build(
        cls,
        grid: Grid,
        plan: IPPlan,
        frames: tuple[int, ...] | None = None,
    ) -> "VideoLayout":
        frames = tuple(range(plan.frames)) if frames is None else tuple(frames)
        if not frames:
            raise ValueError("frames must not be empty")
        if len(set(frames)) != len(frames):
            raise ValueError(f"frames contain duplicates: {frames}")

        ranges: dict[Cell, slice] = {}
        token_frame: list[int] = []
        token_scale: list[int] = []
        cursor = 0
        for t in frames:
            if not 0 <= t < plan.frames:
                raise ValueError(f"frame {t} outside [0, {plan.frames})")
            for k in range(grid.num_scales):
                count = grid.cell_tokens(k)
                ranges[(k, t)] = slice(cursor, cursor + count)
                token_frame.extend([t] * count)
                token_scale.extend([k] * count)
                cursor += count

        expected = len(frames) * grid.tokens_per_frame
        if cursor != expected:
            raise AssertionError(f"layout has {cursor} tokens, expected {expected}")

        return cls(
            grid=grid,
            frames=frames,
            ranges=ranges,
            token_frame=tuple(token_frame),
            token_scale=tuple(token_scale),
            tokens_per_frame=grid.tokens_per_frame,
        )

    # ------------------------------------------------------------------
    @property
    def num_tokens(self) -> int:
        return len(self.token_frame)

    def token_slice(self, cell: Cell) -> slice:
        try:
            return self.ranges[cell]
        except KeyError as exc:
            raise KeyError(f"cell {cell} is not in this layout") from exc

    def frame_slice(self, t: int) -> slice:
        start = self.frames.index(t) * self.tokens_per_frame
        return slice(start, start + self.tokens_per_frame)

    def frame_offset(self, t: int) -> int:
        return self.frames.index(t) * self.tokens_per_frame

    def is_sos_cell(self, cell: Cell) -> bool:
        """True for the ``k = 0`` cell whose input slot is the SOS embedding."""
        return cell[0] == 0

    def prefix_tokens(self, k: int) -> int:
        """Tokens of scales ``< k`` inside one frame."""
        return sum(self.grid.cell_tokens(k2) for k2 in range(k))

    def rope_positions(self, t: int) -> list[int]:
        """Per-frame RoPE index of every token of frame ``t``.

        The pretrained 2D RoPE cache is built for a *single* image, so a
        multi-frame sequence has to reuse it frame by frame.  These are the
        indices into that per-frame cache; tile the cache with
        :func:`tile_rope_cache` instead of indexing it with the flat position.
        """
        out: list[int] = []
        for k in range(self.grid.num_scales):
            out.extend([self.prefix_tokens(k) + i for i in range(self.grid.cell_tokens(k))])
        if len(out) != self.tokens_per_frame:  # pragma: no cover - invariant
            raise AssertionError("rope positions do not match one frame")
        return out

    def token_frame_tensor(self, device=None) -> torch.Tensor:
        return torch.as_tensor(self.token_frame, dtype=torch.long, device=device)

    def token_scale_tensor(self, device=None) -> torch.Tensor:
        return torch.as_tensor(self.token_scale, dtype=torch.long, device=device)

    def segment_of_token(self, device=None) -> torch.Tensor:
        """Flat token -> cell index (position in ``self.frames`` order)."""
        index = {cell: i for i, cell in enumerate(self.ranges)}
        return torch.as_tensor(
            [index[(k, t)] for k, t in zip(self.token_scale, self.token_frame)],
            dtype=torch.long,
            device=device,
        )

    def describe(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "tokens": self.num_tokens,
            "tokens_per_frame": self.tokens_per_frame,
            "scales": self.grid.num_scales,
        }


def tile_rope_cache(cache: torch.Tensor, frames: int, tokens_per_frame: int) -> torch.Tensor:
    """Repeat a single-image RoPE cache along the token axis.

    ``cache`` is ``(2, 1, 1, 1, L_img, half_dim)`` (the shape built by
    ``precompute_rope2d_freqs_grid``).  The result is
    ``(2, 1, 1, 1, frames * L_img, half_dim)``, i.e. frame ``t`` reuses exactly
    the same spatial positions — which is what "same 2D RoPE for every frame"
    means.
    """
    if cache.ndim != 6:
        raise ValueError(f"unexpected rope cache shape {tuple(cache.shape)}")
    if cache.shape[4] < tokens_per_frame:
        raise ValueError(
            f"rope cache holds {cache.shape[4]} positions, need {tokens_per_frame}"
        )
    per_frame = cache[:, :, :, :, :tokens_per_frame]
    repeated = per_frame.unsqueeze(4).expand(-1, -1, -1, -1, frames, -1, -1)
    return repeated.reshape(2, 1, 1, 1, frames * tokens_per_frame, cache.shape[-1])


def check_target_alignment(layout: VideoLayout) -> None:
    """Every token must have exactly one target and one input slot."""
    covered = torch.zeros(layout.num_tokens, dtype=torch.long)
    for sl in layout.ranges.values():
        covered[sl] += 1
    if not bool((covered == 1).all()):
        raise AssertionError("token ranges overlap or leave holes")
