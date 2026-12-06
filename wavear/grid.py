"""Token grid for multi-scale autoregressive image / video coding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


Cell = tuple[int, int]  # (scale index k, frame index t)


@dataclass(frozen=True, order=True)
class Scale:
    """One scale of the multi-scale residual quantizer.

    A scale is a spatial grid of ``height * width`` tokens.  The token at a
    position is a ``d``-bit BSQ code, so the scale itself does not know about
    the bit depth; that belongs to the model / quantizer.
    """

    index: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"scale index must be >= 0, got {self.index}")
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"scale {self.index} has invalid size {self.height}x{self.width}"
            )

    @property
    def tokens(self) -> int:
        return self.height * self.width

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Scale(k={self.index}, h={self.height}, w={self.width})"


@dataclass(frozen=True)
class Grid:
    """A ``(K scales) x (T frames)`` cell grid.

    For the image-only case ``frames == 1`` and every cell is a 2-D scale.
    For the per-frame 2-D VAE video case ``frames > 1`` and each frame has
    the same 2-D scale schedule; the temporal axis is handled by the AR,
    not by the VAE.
    """

    scales: tuple[Scale, ...]
    frames: int = 1

    def __post_init__(self) -> None:
        if self.frames <= 0:
            raise ValueError(f"frames must be >= 1, got {self.frames}")
        if not self.scales:
            raise ValueError("scales must not be empty")
        for i, scale in enumerate(self.scales):
            if scale.index != i:
                raise ValueError(
                    f"scales must be indexed 0..K-1 in order; "
                    f"position {i} has index {scale.index}"
                )

    # ------------------------------------------------------------------
    # basic properties
    # ------------------------------------------------------------------
    @property
    def num_scales(self) -> int:
        return len(self.scales)

    @property
    def num_cells(self) -> int:
        return self.num_scales * self.frames

    @property
    def tokens_per_frame(self) -> int:
        return sum(scale.tokens for scale in self.scales)

    @property
    def num_tokens(self) -> int:
        return self.frames * self.tokens_per_frame

    def scale(self, k: int) -> Scale:
        if not 0 <= k < self.num_scales:
            raise IndexError(f"scale index {k} out of range [0, {self.num_scales})")
        return self.scales[k]

    def cell_tokens(self, k: int) -> int:
        return self.scale(k).tokens

    def contains(self, cell: Cell) -> bool:
        k, t = cell
        return 0 <= k < self.num_scales and 0 <= t < self.frames

    # ------------------------------------------------------------------
    # enumerations
    # ------------------------------------------------------------------
    def all_cells(self) -> tuple[Cell, ...]:
        """All cells in frame-major order (t outer, k inner)."""
        return tuple((k, t) for t in range(self.frames) for k in range(self.num_scales))

    def frame(self, t: int) -> tuple[Cell, ...]:
        if not 0 <= t < self.frames:
            raise IndexError(f"frame {t} out of range [0, {self.frames})")
        return tuple((k, t) for k in range(self.num_scales))

    def scale_cells(self, k: int) -> tuple[Cell, ...]:
        if not 0 <= k < self.num_scales:
            raise IndexError(f"scale {k} out of range [0, {self.num_scales})")
        return tuple((k, t) for t in range(self.frames))

    def diagonal(self, n: int) -> tuple[Cell, ...]:
        """Cells with ``k + t == n``, ordered by increasing k."""
        return tuple(
            (k, n - k)
            for k in range(self.num_scales)
            if 0 <= n - k < self.frames
        )

    def iter_diagonals(self) -> Iterator[tuple[Cell, ...]]:
        for n in range(self.num_scales + self.frames - 1):
            yield self.diagonal(n)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        sizes = ", ".join(f"{s.height}x{s.width}" for s in self.scales)
        return f"Grid(K={self.num_scales}, T={self.frames}, scales=[{sizes}])"
