"""Metrics and rate accounting for the tokenizer group (INTERFACES §5).

Rules that are easy to get wrong:

* PSNR is **recorded only** (AGENTS §7.5): it is never a gate and never a claim.
* ``nominal_bits`` (payload bits actually written, no entropy coding) is **not**
  bpp.  The real rate needs the AR probabilities / entropy coder; this module
  reports ``nominal_bits`` and ``raw_bytes`` separately and never calls them
  bpp.
* LPIPS / DISTS imports are lazy: the 2026-12 cluster image may not have them,
  and a missing perceptual metric must fail loudly only where it is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch

from .grid import Cell


# ----------------------------------------------------------------------
# perceptual metrics
# ----------------------------------------------------------------------
class Perceptual:
    """LPIPS-Alex wrapper on ``[-1, 1]`` RGB, frames folded into the batch."""

    def __init__(
        self,
        *,
        net: str = "alex",
        device: str | torch.device = "cuda",
        chunk: int = 4,
    ) -> None:
        try:
            import lpips  # type: ignore
        except ImportError as exc:  # pragma: no cover - cluster dependent
            raise ImportError(
                "lpips is not installed; T3 L_perc / LPIPS evaluation needs it. "
                "Install only `lpips` (DESIGN_REPLY §8), not the full requirements."
            ) from exc
        self.device = torch.device(device)
        self.chunk = max(1, int(chunk))
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        self.model.requires_grad_(False)

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``(B,3,T,H,W)`` or ``(B,3,H,W)`` in ``[-1,1]`` -> scalar tensor."""
        squeeze = a.ndim == 4
        if squeeze:
            a, b = a.unsqueeze(2), b.unsqueeze(2)
        if a.shape != b.shape:
            raise ValueError(f"LPIPS shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
        flat_a, flat_b = _flatten_frames(a, b)
        return _chunked_mean(
            lambda x, y: self.model(x, y, normalize=True),
            flat_a,
            flat_b,
            self.chunk,
        )

    def temporal(self, gt: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
        """LPIPS on temporal differences (no flow / warping).

        ``LPIPS(Δrec/2, Δgt/2)`` asks whether the *motion pattern* matches,
        instead of rewarding a static reconstruction (which plain
        ``LPIPS(rec_t, rec_{t-1})`` would do).
        """
        d_gt = (gt[:, :, 1:] - gt[:, :, :-1]) / 2
        d_rec = (rec[:, :, 1:] - rec[:, :, :-1]) / 2
        return self(d_rec, d_gt)


class Dists:
    """DISTS wrapper; accepts either ``DISTS_pytorch`` or ``piq``."""

    def __init__(
        self, *, device: str | torch.device = "cuda", chunk: int = 4
    ) -> None:
        self.device = torch.device(device)
        self.chunk = max(1, int(chunk))
        try:
            from DISTS_pytorch import DISTS  # type: ignore

            self.model = DISTS().to(self.device).eval()
            self.kind = "DISTS_pytorch"
        except ImportError:
            try:
                import piq  # type: ignore

                cls = getattr(piq, "DISTS", None)
                if cls is None:
                    raise ImportError("piq has no DISTS")
                self.model = cls().to(self.device).eval()
                self.kind = "piq"
            except ImportError as exc:  # pragma: no cover - cluster dependent
                raise ImportError(
                    "DISTS is unavailable: install `DISTS_pytorch` or a `piq` "
                    "build that exports DISTS.  T3/T4 can run without it and "
                    "must record `dists=unavailable` (DESIGN_REPLY §8)."
                ) from exc
        self.model.requires_grad_(False)

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        flat_a, flat_b = _flatten_frames(a, b)
        return _chunked_mean(lambda x, y: self.model(x, y), flat_a, flat_b, self.chunk)


def _flatten_frames(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    squeeze = a.ndim == 4
    if squeeze:
        a, b = a.unsqueeze(2), b.unsqueeze(2)
    if a.shape != b.shape:
        raise ValueError(f"metric shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    b_, c, t, h, w = a.shape
    return (
        a.permute(0, 2, 1, 3, 4).reshape(b_ * t, c, h, w),
        b.permute(0, 2, 1, 3, 4).reshape(b_ * t, c, h, w),
    )


def _chunked_mean(fn, a: torch.Tensor, b: torch.Tensor, chunk: int) -> torch.Tensor:
    """Average a per-frame metric without materialising all frames at once.

    LPIPS/DISTS on a 33-frame 720p clip in one call allocates >7 GiB; 4-frame
    chunks keep the same mean (the metric is per-frame).
    """
    total = None
    count = 0
    for i in range(0, a.shape[0], max(1, chunk)):
        value = fn(a[i : i + chunk], b[i : i + chunk])
        n = int(value.numel())
        total = value.sum() if total is None else total + value.sum()
        count += n
    if total is None or count == 0:
        raise ValueError("empty metric input")
    return total / count


def try_dists(device: str | torch.device = "cuda", *, chunk: int = 4) -> Dists | None:
    try:
        return Dists(device=device, chunk=chunk)
    except ImportError:
        return None


# ----------------------------------------------------------------------
# PSNR (recorded, never a gate)
# ----------------------------------------------------------------------
def psnr(gt: torch.Tensor, rec: torch.Tensor, *, data_range: float = 2.0) -> torch.Tensor:
    """Mean PSNR over ``(B, T)``; inputs in ``[-1, 1]``."""
    mse = (gt - rec).pow(2).flatten(2).mean(dim=2)
    return (10.0 * torch.log10(data_range**2 / mse.clamp_min(1e-12))).mean()


# ----------------------------------------------------------------------
# rate accounting
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Rate:
    nominal_bits: int
    nominal_bits_per_pixel: float
    raw_bytes: int
    bits_per_scale: tuple[int, ...]
    pixels: int

    def as_dict(self) -> dict[str, object]:
        return {
            "nominal_bits": self.nominal_bits,
            "nominal_bits_per_pixel": self.nominal_bits_per_pixel,
            "raw_bytes": self.raw_bytes,
            "bits_per_scale": list(self.bits_per_scale),
            "pixels": self.pixels,
        }


def rate_of(
    bits_by_cell: Mapping[Cell, torch.Tensor],
    *,
    height: int,
    width: int,
    frames: int,
    num_scales: int | None = None,
    scales: Iterable[int] | None = None,
) -> Rate:
    """Nominal payload bits for the tokens actually written.

    This is **not** a rate: the AR / entropy coder turns the same bits into a
    different number of bytes.  Report it as ``nominal_bits``.
    """
    if height < 1 or width < 1 or frames < 1:
        raise ValueError("height / width / frames must be >= 1")
    k_max = (max(k for k, _ in bits_by_cell) + 1) if num_scales is None else num_scales
    keep = set(range(k_max)) if scales is None else set(scales)
    per_scale = [0] * k_max
    for (k, _), bits in bits_by_cell.items():
        if k in keep:
            per_scale[k] += int(bits.numel())
    total = sum(per_scale)
    pixels = height * width * frames
    return Rate(
        nominal_bits=total,
        nominal_bits_per_pixel=total / pixels,
        raw_bytes=math.ceil(total / 8),
        bits_per_scale=tuple(per_scale),
        pixels=pixels,
    )


# ----------------------------------------------------------------------
# one row of reconstruction metrics
# ----------------------------------------------------------------------
@dataclass
class ReconMetrics:
    lpips: float | None
    dists: float | None
    psnr: float | None
    t_lpips: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "lpips": self.lpips,
            "dists": self.dists,
            "psnr": self.psnr,
            "t_lpips": self.t_lpips,
        }


def recon_metrics(
    gt: torch.Tensor,
    rec: torch.Tensor,
    *,
    perceptual: Perceptual | None = None,
    dists: Dists | None = None,
) -> ReconMetrics:
    if gt.shape != rec.shape or gt.ndim != 5:
        raise ValueError(f"need matching (B,3,T,H,W), got {tuple(gt.shape)} / {tuple(rec.shape)}")
    with torch.no_grad():
        return ReconMetrics(
            lpips=None if perceptual is None else float(perceptual(rec, gt).item()),
            dists=None if dists is None else float(dists(rec, gt).item()),
            psnr=float(psnr(gt, rec).item()),
            t_lpips=(
                None
                if perceptual is None or gt.shape[2] < 2
                else float(perceptual.temporal(gt, rec).item())
            ),
        )


def mean_metrics(rows: Iterable[ReconMetrics | Mapping[str, object]]) -> dict[str, float | None]:
    """Average a list of rows; ``None`` if every value is missing."""
    keys = ("lpips", "dists", "psnr", "t_lpips")
    out: dict[str, float | None] = {}
    for key in keys:
        values = []
        for row in rows:
            value = row.get(key) if isinstance(row, Mapping) else getattr(row, key)
            if value is not None:
                values.append(float(value))
        out[key] = sum(values) / len(values) if values else None
    return out


def frame_count_guard(frames: int, *, min_frames: int = 2) -> None:
    if frames < min_frames:
        raise ValueError(f"need at least {min_frames} frames, got {frames}")
