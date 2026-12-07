"""T1: VAE-only rate ladder (PLAN §3.2).

Truncate the multi-scale residual at ``k_tx`` (keep scales ``0 .. k_tx-1``,
zero the rest), decode, and report ``nominal_bits`` vs LPIPS / DISTS / PSNR.

This is **not** a codec R-D point: there is no AR completion and no entropy
coder, so the suffix is simply missing.  It measures how much information each
scale carries, and it is the frozen-2D baseline T3 has to not regress from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from .tok_metrics import Dists, Perceptual, Rate, ReconMetrics, mean_metrics, rate_of, recon_metrics
from .tok_vae import ClipCodes, decode, encode_clip, sum_codes_from_cells


@dataclass
class LadderPoint:
    k_tx: int
    rate: Rate
    metrics: ReconMetrics

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"k_tx": self.k_tx}
        out.update(self.rate.as_dict())
        out.update(self.metrics.as_dict())
        return out


def check_k_txs(k_txs: Iterable[int], num_scales: int) -> tuple[int, ...]:
    k_txs = tuple(sorted({int(k) for k in k_txs}))
    if not k_txs:
        raise ValueError("k_txs is empty")
    if k_txs[0] < 1 or k_txs[-1] > num_scales:
        raise ValueError(f"k_tx must be in [1, {num_scales}], got {k_txs}")
    return k_txs


def ladder_for_clip(
    vae,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    k_txs: Iterable[int],
    *,
    temporal: bool = False,
    perceptual: Perceptual | None = None,
    dists: Dists | None = None,
) -> list[LadderPoint]:
    """One clip -> one row per ``k_tx`` (all with the same GT frames)."""
    if frames.ndim != 5:
        raise ValueError(f"frames must be (B,3,T,H,W), got {tuple(frames.shape)}")
    k_txs = check_k_txs(k_txs, len(schedule))
    b, _, t, h, w = frames.shape
    with torch.no_grad():
        codes, _ = encode_clip(vae, frames, schedule, temporal=temporal)
        rows = []
        for k_tx in k_txs:
            summed = sum_codes_from_cells(codes, k_tx=k_tx)
            recon = decode(vae, summed, temporal=temporal)
            rows.append(
                LadderPoint(
                    k_tx=k_tx,
                    rate=rate_of(
                        codes.bits_by_cell,
                        height=h,
                        width=w,
                        frames=t,
                        num_scales=len(schedule),
                        scales=range(k_tx),
                    ),
                    metrics=recon_metrics(
                        frames, recon, perceptual=perceptual, dists=dists
                    ),
                )
            )
    return rows


def aggregate_ladder(rows: list[LadderPoint]) -> dict[str, object]:
    """Average per-``k_tx`` points; ``nominal_bits`` is per clip."""
    if not rows:
        raise ValueError("no ladder rows")
    by_k: dict[int, list[LadderPoint]] = {}
    for row in rows:
        by_k.setdefault(row.k_tx, []).append(row)
    out: dict[str, object] = {}
    for k_tx in sorted(by_k):
        group = by_k[k_tx]
        mean_rate = {
            "nominal_bits": sum(r.rate.nominal_bits for r in group) / len(group),
            "nominal_bits_per_pixel": sum(
                r.rate.nominal_bits_per_pixel for r in group
            )
            / len(group),
            "raw_bytes": sum(r.rate.raw_bytes for r in group) / len(group),
        }
        metrics = mean_metrics([r.metrics for r in group])
        out[str(k_tx)] = {
            "k_tx": k_tx,
            "clips": len(group),
            **mean_rate,
            **metrics,
        }
    return out
