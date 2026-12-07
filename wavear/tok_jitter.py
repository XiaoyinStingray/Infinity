"""T2: adjacent-frame jitter / temporal redundancy diagnostics (PLAN §3.2).

The 2D tokenizer quantizes every frame independently, so the gap between
``H(b_t)`` and ``H(b_t | b_{t-1})`` is exactly the redundancy a temporal-aware
tokenizer could remove.  This module measures it per scale and per bit.

What is reported (all on **val**; see :mod:`tools.tok_t2_jitter`):

* ``flip_rate`` / ``copy_rate``: fraction of bits that differ / agree with the
  previous frame;
* ``entropy``: ``H(b_t)`` per bit position;
* ``entropy_cond``: ``H(b_t | b_{t-1})``;
* ``redundancy`` = ``1 - H(b_t | b_{t-1}) / H(b_t)``;
* ``delta_bits_per_frame``: ``N_k * mean_d H(b_t XOR b_{t-1})`` -- the bits a
  trivial previous-frame delta coder would need; a diagnostic, not a codec;
* ``latent_rel_drift``: ``||q_t - q_{t-1}|| / ||q_{t-1}||``.

Counts are additive, so shards can be merged exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .grid import Cell
from .token import ClipCodes

EPS = 1e-12


def _entropy(counts: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Entropy in bits (log2)."""
    total = counts.sum(dim=dim, keepdim=True).clamp_min(EPS)
    probs = counts / total
    return -(probs.clamp_min(EPS).log2() * probs).sum(dim=dim)


@dataclass(frozen=True)
class ScaleJitter:
    scale: int
    tokens: int
    dim: int
    frames: int
    flip_rate: float
    copy_rate: float
    entropy: float
    entropy_cond: float
    redundancy: float
    delta_bits_per_frame: float
    latent_rel_drift: float
    latent_cos: float

    def as_dict(self) -> dict[str, object]:
        return {
            "scale": self.scale,
            "tokens": self.tokens,
            "dim": self.dim,
            "pairs": self.frames,
            "flip_rate": self.flip_rate,
            "copy_rate": self.copy_rate,
            "entropy": self.entropy,
            "entropy_cond": self.entropy_cond,
            "redundancy": self.redundancy,
            "delta_bits_per_frame": self.delta_bits_per_frame,
            "latent_rel_drift": self.latent_rel_drift,
            "latent_cos": self.latent_cos,
        }


class JitterAccumulator:
    """Additive per-scale bit counts + latent drift sums."""

    def __init__(self, tokens_per_scale: list[int], dim: int) -> None:
        if not tokens_per_scale:
            raise ValueError("tokens_per_scale is empty")
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.tokens_per_scale = list(tokens_per_scale)
        self.dim = int(dim)
        self.num_scales = len(self.tokens_per_scale)
        #: (K, d, 2, 2) counts of (prev, cur) bits
        self.counts = torch.zeros(self.num_scales, self.dim, 2, 2, dtype=torch.float64)
        #: per-scale number of frame pairs, for the drift mean
        self.pairs = [0] * self.num_scales
        self.drift_sum = [0.0] * self.num_scales
        self.cos_sum = [0.0] * self.num_scales

    # ------------------------------------------------------------------
    def update(
        self,
        q_by_cell: dict[Cell, torch.Tensor],
        bits_by_cell: dict[Cell, torch.Tensor],
        t_to: int,
        t_from: int,
    ) -> None:
        if t_to != t_from + 1:
            raise ValueError(f"need adjacent frames, got {t_from} -> {t_to}")
        for k in range(self.num_scales):
            key_a, key_b = (k, t_from), (k, t_to)
            if key_a not in bits_by_cell or key_b not in bits_by_cell:
                raise KeyError(f"missing bits for {key_a} / {key_b}")
            prev = bits_by_cell[key_a].detach().reshape(-1, self.dim).long().cpu()
            cur = bits_by_cell[key_b].detach().reshape(-1, self.dim).long().cpu()
            if prev.shape != cur.shape:
                raise ValueError(
                    f"scale {k}: bit shape {tuple(prev.shape)} vs {tuple(cur.shape)}"
                )
            index = prev * 2 + cur
            for d in range(self.dim):
                self.counts[k, d] += torch.bincount(
                    index[:, d], minlength=4
                ).reshape(2, 2).double()

            qa, qb = q_by_cell[key_a], q_by_cell[key_b]
            if qa.shape != qb.shape:
                raise ValueError(f"scale {k}: q shape {tuple(qa.shape)} vs {tuple(qb.shape)}")
            flat_a = qa.detach().double().reshape(qa.shape[0], -1)
            flat_b = qb.detach().double().reshape(qb.shape[0], -1)
            diff = (flat_b - flat_a).norm(dim=1)
            denom = flat_a.norm(dim=1).clamp_min(EPS)
            self.drift_sum[k] += float((diff / denom).sum().item())
            cos = torch.nn.functional.cosine_similarity(flat_a, flat_b, dim=1, eps=EPS)
            self.cos_sum[k] += float(cos.sum().item())
            self.pairs[k] += int(flat_a.shape[0])

    # ------------------------------------------------------------------
    def merge(self, other: "JitterAccumulator") -> "JitterAccumulator":
        if (self.num_scales, self.dim) != (other.num_scales, other.dim):
            raise ValueError("cannot merge accumulators with different shapes")
        if self.tokens_per_scale != other.tokens_per_scale:
            raise ValueError("cannot merge accumulators with different tokens_per_scale")
        self.counts += other.counts
        for k in range(self.num_scales):
            self.pairs[k] += other.pairs[k]
            self.drift_sum[k] += other.drift_sum[k]
            self.cos_sum[k] += other.cos_sum[k]
        return self

    # ------------------------------------------------------------------
    def finalize(self) -> dict[int, ScaleJitter]:
        out: dict[int, ScaleJitter] = {}
        for k in range(self.num_scales):
            c = self.counts[k]  # (d, 2, 2)
            total = c.sum()
            if total <= 0:
                raise ValueError(f"scale {k} has no counts")
            flip = float((c[:, 0, 1].sum() + c[:, 1, 0].sum()).item() / total.item())
            cur = c.sum(dim=1)  # (d, 2) current-bit marginal
            prev = c.sum(dim=2)  # (d, 2) previous-bit marginal
            h_cur = _entropy(cur, dim=-1)  # (d,)
            h_cond = (_entropy(c, dim=-1) * (prev / total)).sum(dim=-1)  # (d,)
            h_xor = _binary_entropy(flip)
            h_cur_mean = float(h_cur.mean().item())
            h_cond_mean = float(h_cond.mean().item())
            redundancy = 0.0 if h_cur_mean <= 1e-9 else 1.0 - h_cond_mean / h_cur_mean
            pairs = max(self.pairs[k], 1)
            out[k] = ScaleJitter(
                scale=k,
                tokens=self.tokens_per_scale[k],
                dim=self.dim,
                frames=self.pairs[k],
                flip_rate=flip,
                copy_rate=1.0 - flip,
                entropy=h_cur_mean,
                entropy_cond=h_cond_mean,
                redundancy=float(redundancy),
                delta_bits_per_frame=self.tokens_per_scale[k] * h_xor,
                latent_rel_drift=self.drift_sum[k] / pairs,
                latent_cos=self.cos_sum[k] / pairs,
            )
        return out

    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, object]:
        return {
            "tokens_per_scale": list(self.tokens_per_scale),
            "dim": self.dim,
            "counts": self.counts.tolist(),
            "pairs": list(self.pairs),
            "drift_sum": list(self.drift_sum),
            "cos_sum": list(self.cos_sum),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, object]) -> "JitterAccumulator":
        acc = cls(list(data["tokens_per_scale"]), int(data["dim"]))  # type: ignore[arg-type]
        acc.counts = torch.tensor(data["counts"], dtype=torch.float64)
        acc.pairs = [int(x) for x in data["pairs"]]  # type: ignore[union-attr]
        acc.drift_sum = [float(x) for x in data["drift_sum"]]  # type: ignore[union-attr]
        acc.cos_sum = [float(x) for x in data["cos_sum"]]  # type: ignore[union-attr]
        return acc


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def accumulate_clip(acc: JitterAccumulator, codes: ClipCodes) -> None:
    frames = sorted({t for _, t in codes.bits_by_cell})
    for t_from, t_to in zip(frames, frames[1:]):
        acc.update(codes.q_by_cell, codes.bits_by_cell, t_to, t_from)


def merge_state_dicts(states: list[dict[str, object]]) -> JitterAccumulator:
    if not states:
        raise ValueError("no shard states")
    acc = JitterAccumulator.from_state_dict(states[0])
    for state in states[1:]:
        acc.merge(JitterAccumulator.from_state_dict(state))
    return acc


def summary(acc: JitterAccumulator) -> dict[str, object]:
    per_scale = acc.finalize()
    rows = [per_scale[k] for k in sorted(per_scale)]
    total_bits = sum(r.tokens * r.dim * max(r.frames, 0) for r in rows)
    delta_bits = sum(r.delta_bits_per_frame * max(r.frames, 0) for r in rows)
    return {
        "per_scale": {str(k): v.as_dict() for k, v in per_scale.items()},
        "flip_rate": _weighted(rows, "flip_rate", "tokens"),
        "redundancy": _weighted(rows, "redundancy", "tokens"),
        "delta_bits_per_frame": sum(r.delta_bits_per_frame for r in rows),
        "full_bits_per_frame": sum(r.tokens * r.dim for r in rows),
        "measured_bits": total_bits,
        "delta_bits": delta_bits,
        "delta_ratio": (delta_bits / total_bits) if total_bits else None,
    }


def _weighted(rows: list[ScaleJitter], field: str, weight: str) -> float:
    num = sum(getattr(r, field) * getattr(r, weight) for r in rows)
    den = sum(getattr(r, weight) for r in rows)
    return num / den if den else 0.0
