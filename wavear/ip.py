"""I/P frame schedule for the v2 temporal AR (PLAN §2.7, §2.9).

A clip is a sequence of frames.  The first frame of every GOP is an intra
frame (I); the remaining frames are predicted (P).  A P frame transmits the
scales ``k < k_tx`` and generates ``k >= k_tx``; an I frame transmits every
scale.

This module is pure Python (no torch, no model) so the encoder, the decoder,
the dataloader and the unit tests all share one definition of "what is
transmitted, what is generated, and which cells are the references".

Design readings encoded here (see ``docs/groups/ar/DESIGN_REPLY.md``):

* ``i_period`` defaults to ``gop``; frames ``t % i_period == 0`` are I.
  With ``G = 32`` a GOP holds 31 P frames (``t = 1..31``), so a 33-frame clip
  has an I frame at both ends.  ``E_time`` indexes ``dt_i - 1`` and covers
  ``1..31``, which matches the reply's "覆盖 1..31".
* ``k_tx`` is one value for the whole clip (owner decision, 2026-12-06).
* Decode order is time-major, then coarse -> fine inside a frame.

Nothing here is hard-coded to 33 frames / 720p: pass ``frames``, ``gop``,
``k_tx`` and ``num_scales`` explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .grid import Cell, Grid

I_FRAME = "I"
P_FRAME = "P"


@dataclass(frozen=True)
class IPPlan:
    """Which frames are I / P, what is transmitted, and what is referenced.

    Default GOP structure (owner decision 2026-12-06, D8): **the first frame is
    I and every later frame is P** — i.e. one GOP per clip, ``i_period =
    frames``.  Pass ``i_period`` to insert periodic I frames (e.g. ``32`` for
    a 129-frame clip) if that is ever wanted; nothing else changes.
    """

    frames: int
    num_scales: int
    k_tx: int = 2
    i_period: int | None = None

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError(f"frames must be >= 1, got {self.frames}")
        if self.num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {self.num_scales}")
        if not 0 <= self.k_tx <= self.num_scales:
            raise ValueError(
                f"k_tx must be in [0, {self.num_scales}], got {self.k_tx}"
            )
        if self.resolved_i_period < 1:
            raise ValueError("i_period must be >= 1")

    # ------------------------------------------------------------------
    # basic geometry
    # ------------------------------------------------------------------
    @property
    def resolved_i_period(self) -> int:
        """Frames between I frames; the default is one GOP per clip."""
        return self.frames if self.i_period is None else self.i_period

    @property
    def gop(self) -> int:
        """Nominal GOP length (= I-frame period), recorded in the header."""
        return self.resolved_i_period

    @property
    def p_per_gop(self) -> int:
        """Number of P frames between two I frames."""
        return self.resolved_i_period - 1

    def is_i(self, t: int) -> bool:
        return t % self.resolved_i_period == 0

    def role(self, t: int) -> str:
        return I_FRAME if self.is_i(t) else P_FRAME

    def last_i(self, t: int) -> int:
        """Frame index of the most recent I frame (``t`` itself if I)."""
        return (t // self.resolved_i_period) * self.resolved_i_period

    def dt_i(self, t: int) -> int:
        """Distance to the last I frame; 0 on an I frame."""
        return t - self.last_i(t)

    def short_ref(self, t: int) -> int | None:
        return t - 1 if t > 0 else None

    def long_ref(self, t: int) -> int | None:
        return self.last_i(t) if not self.is_i(t) else None

    def i_frames(self) -> tuple[int, ...]:
        return tuple(t for t in range(self.frames) if self.is_i(t))

    @property
    def etime_size(self) -> int:
        """Rows needed by the ``E_time`` table: the largest ``dt_i`` of a P frame."""
        return max((self.dt_i(t) for t in range(self.frames) if not self.is_i(t)), default=0)

    # ------------------------------------------------------------------
    # rate: what enters the bitstream
    # ------------------------------------------------------------------
    def tx_scales(self, t: int) -> tuple[int, ...]:
        """Scales whose bits are written to the stream for frame ``t``."""
        if self.is_i(t):
            return tuple(range(self.num_scales))
        return tuple(range(self.k_tx))

    def is_transmitted(self, cell: Cell) -> bool:
        k, t = cell
        return k < self.k_tx if not self.is_i(t) else True

    def tx_set(self, t: int | None = None) -> frozenset[Cell]:
        """Cells of one frame (or the whole clip) that are transmitted."""
        if t is None:
            return frozenset(
                (k, tt)
                for tt in range(self.frames)
                for k in self.tx_scales(tt)
            )
        return frozenset((k, t) for k in self.tx_scales(t))

    def suffix_set(self, t: int) -> frozenset[int]:
        """Scales generated at decode time (``k >= k_tx`` on a P frame)."""
        return frozenset(range(self.k_tx, self.num_scales))

    # ------------------------------------------------------------------
    # order / references
    # ------------------------------------------------------------------
    def decode_order(
        self, frames: Iterable[int] | None = None
    ) -> tuple[Cell, ...]:
        """Time-major, coarse -> fine: ``[(0,t), (1,t), ..., (K-1,t), (0,t+1)]``."""
        keep = range(self.frames) if frames is None else tuple(frames)
        return tuple(
            (k, t) for t in keep for k in range(self.num_scales)
        )

    def ref_frames(self, t: int) -> dict[str, int]:
        """Named reference frames of a P frame (empty on an I frame)."""
        if self.is_i(t):
            return {}
        refs = {"short": t - 1}
        if self.last_i(t) != t - 1:
            refs["long"] = self.last_i(t)
        return refs

    # ------------------------------------------------------------------
    # training windows (D2 / D4)
    # ------------------------------------------------------------------
    def window_at(self, start: int, width: int, gop_index: int = 0) -> tuple[int, ...]:
        """``width`` consecutive P frames, ``start`` P frames after the I frame."""
        self.check_window(start, width)
        i0 = gop_index * self.resolved_i_period
        return tuple(i0 + start + 1 + j for j in range(width))

    def check_window(self, start: int, width: int) -> None:
        if width < 1:
            raise ValueError(f"width must be >= 1, got {width}")
        if width > self.p_per_gop:
            raise ValueError(
                f"window width {width} exceeds the {self.p_per_gop} P frames "
                f"of one GOP (G={self.resolved_i_period}); widen G or shrink W"
            )
        if not 0 <= start <= self.p_per_gop - width:
            raise ValueError(
                f"start must be in [0, {self.p_per_gop - width}], got {start}"
            )

    def max_start(self, width: int) -> int:
        return self.p_per_gop - width

    def sample_start(self, width: int, generator=None) -> int:
        """``s ~ U[0, G - W]`` (inclusive), clamped to whole P frames."""
        self.check_window(0, width)
        hi = self.max_start(width)
        if generator is None:
            import random

            return random.randint(0, hi)
        import torch

        return int(torch.randint(0, hi + 1, (1,), generator=generator).item())

    def time_index(self, t: int) -> int:
        """``E_time`` table index: ``dt_i - 1`` (P frames only)."""
        if self.is_i(t):
            raise ValueError(f"frame {t} is an I frame; E_time is P-frame only")
        index = self.dt_i(t) - 1
        if not 0 <= index < self.etime_size:
            raise ValueError(
                f"E_time index {index} outside table of size {self.etime_size} "
                f"(t={t}, dt_i={self.dt_i(t)})"
            )
        return index

    # ------------------------------------------------------------------
    # header
    # ------------------------------------------------------------------
    def header_fields(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "num_scales": self.num_scales,
            "gop": self.gop,
            "etime_size": self.etime_size,
            "k_tx": self.k_tx,
            "i_period": self.resolved_i_period,
            "i_flags": tuple(self.is_i(t) for t in range(self.frames)),
        }


def plan_for_grid(grid: Grid, k_tx: int = 2, **kwargs) -> IPPlan:
    """Build a plan whose ``frames`` / ``num_scales`` match ``grid``."""
    return IPPlan(
        frames=grid.frames,
        num_scales=grid.num_scales,
        k_tx=k_tx,
        **kwargs,
    )


def frame_major_order(plan: IPPlan) -> tuple[Cell, ...]:
    """Convenience alias used by tests and by the smoke scripts."""
    return plan.decode_order()


def summarize(plan: IPPlan) -> dict[str, object]:
    counts = {I_FRAME: 0, P_FRAME: 0}
    for t in range(plan.frames):
        counts[plan.role(t)] += 1
    return {
        "frames": plan.frames,
        "gop": plan.gop,
        "k_tx": plan.k_tx,
        "i_frames": counts[I_FRAME],
        "p_frames": counts[P_FRAME],
        "tx_cells": len(plan.tx_set()),
        "total_cells": plan.frames * plan.num_scales,
    }


def check_sequence(frames: Sequence[int]) -> None:
    """Raise unless ``frames`` is a strictly increasing, non-empty sequence."""
    if not frames:
        raise ValueError("frames must not be empty")
    if any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError(f"frames must be strictly increasing, got {frames}")
