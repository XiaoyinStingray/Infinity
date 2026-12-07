"""T4 MRTC: compression-aware tokenizer calibration (PLAN §2.3).

MRTC (Eq 4–8 of the reference paper):

* sample a rate level ``k_tx`` per step (Eq 4);
* teacher-force the frozen AR, take the omitted suffix as **hard top-1**
  (Eq 5, no gradient);
* ``R_tok`` is the cumulative ideal code length of the transmitted prefix;
* ``λ_k = C λ* / prefix_tokens(k_tx)`` (Eq 7), with the video extension
  ``prefix_tokens = I full + P k < k_tx`` (DESIGN_REPLY §4);
* ``L = L_dist + λ_k R_tok`` (Eq 8).

Training shape (DESIGN_REPLY §3): one target frame per step.  Past frames are
encoded by the **current** tokenizer (never a stale cache) and their AR hidden
is detached; only the target frame's prefix carries gradient.

This module deliberately stops at a ``TeacherForcedFrame`` (logits per cell):
the AR v0 wiring is :func:`temporal_infinity_frame`, used once AR v0 exists.
The math, prefix plan, gradient routing and λ schedule are CPU-testable with a
toy AR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn.functional as F

from .grid import Cell, Grid
from .tok_loss import temporal_loss
from .tok_metrics import Perceptual
from .tok_vae import ClipCodes, decode, sum_codes_from_cells
from .token import bits_to_codes


# ----------------------------------------------------------------------
# prefix plan
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PrefixPlan:
    """``k_tx`` + I/P flags: which cells are transmitted (INTERFACES §4).

    Two token counts matter and are different on purpose:

    * :meth:`tx_tokens` is the **clip-level** count used by ``λ_k`` (I full +
      P ``k < k_tx``, DESIGN_REPLY §4);
    * :meth:`target_tx_tokens` is the sampled target frame's count (the
      denominator of that step's mean NLL).

    ``λ*`` is calibrated against the same per-target ``R_tok`` definition, so
    the absolute scale difference is absorbed there; the k-schedule is fixed
    by :meth:`tx_tokens`.
    """

    grid: Grid
    k_tx: int
    i_flags: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.i_flags) != self.grid.frames:
            raise ValueError(
                f"i_flags has {len(self.i_flags)} entries, need {self.grid.frames}"
            )
        if not any(self.i_flags):
            raise ValueError("at least one I frame is required")
        if not 1 <= self.k_tx <= self.grid.num_scales:
            raise ValueError(f"k_tx must be in [1, {self.grid.num_scales}], got {self.k_tx}")

    @property
    def frames(self) -> int:
        return self.grid.frames

    @property
    def num_scales(self) -> int:
        return self.grid.num_scales

    def is_i(self, t: int) -> bool:
        return self.i_flags[t]

    def is_tx(self, cell: Cell) -> bool:
        k, t = cell
        return self.is_i(t) or k < self.k_tx

    def tx_cells(self, t: int | None = None) -> tuple[Cell, ...]:
        frames = range(self.frames) if t is None else (t,)
        out: list[Cell] = []
        for frame in frames:
            limit = self.num_scales if self.is_i(frame) else self.k_tx
            out.extend((k, frame) for k in range(limit))
        return tuple(out)

    def tx_tokens(self) -> int:
        total = 0
        for t in range(self.frames):
            total += self.target_tx_tokens(t)
        return total

    def target_tx_tokens(self, t: int) -> int:
        limit = self.num_scales if self.is_i(t) else self.k_tx
        return sum(self.grid.cell_tokens(k) for k in range(limit))

    def suffix_cells(self, t: int) -> tuple[Cell, ...]:
        start = 0 if self.is_i(t) else self.k_tx
        return tuple((k, t) for k in range(start, self.num_scales))


def gop_plan(grid: Grid, k_tx: int, *, i_period: int | None = None) -> PrefixPlan:
    """One I frame every ``i_period`` frames (default: one GOP per clip)."""
    period = grid.frames if i_period is None else i_period
    if period < 1:
        raise ValueError("i_period must be >= 1")
    flags = tuple(t % period == 0 for t in range(grid.frames))
    return PrefixPlan(grid=grid, k_tx=k_tx, i_flags=flags)


# ----------------------------------------------------------------------
# rate
# ----------------------------------------------------------------------
def bits_nll_bits(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """``-log2 p(bit)`` per bit; ``(B,N,d,2)`` logits, ``(B,N,d)`` bits."""
    if logits.ndim != 4 or logits.shape[-1] != 2:
        raise ValueError(f"logits must be (B,N,d,2), got {tuple(logits.shape)}")
    if tuple(bits.shape) != tuple(logits.shape[:3]):
        raise ValueError(f"bits {tuple(bits.shape)} != logits {tuple(logits.shape[:3])}")
    logp = F.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1)
    return -picked / torch.log(torch.tensor(2.0, device=logits.device))


def rate_bits_from(
    logits_by_cell: dict[Cell, torch.Tensor],
    bits_by_cell: dict[Cell, torch.Tensor],
    plan: PrefixPlan,
    t: int,
) -> torch.Tensor:
    """Cumulative ideal bits of frame ``t``'s transmitted prefix."""
    cells = plan.tx_cells(t)
    if not cells:
        raise ValueError(f"frame {t} transmits no cells at k_tx={plan.k_tx}")
    parts = []
    for cell in cells:
        if cell not in logits_by_cell or cell not in bits_by_cell:
            raise KeyError(f"missing logits/bits for {cell}")
        parts.append(bits_nll_bits(logits_by_cell[cell], bits_by_cell[cell]).sum())
    return torch.stack(parts).sum()


def mean_rate_bits(
    logits_by_cell: dict[Cell, torch.Tensor],
    bits_by_cell: dict[Cell, torch.Tensor],
    plan: PrefixPlan,
    t: int,
) -> torch.Tensor:
    """Mean binary NLL (bits) over frame ``t``'s prefix tokens (Eq 6)."""
    total_bits = rate_bits_from(logits_by_cell, bits_by_cell, plan, t)
    return total_bits / max(plan.target_tx_tokens(t), 1)


def lambda_k(c: float, lambda_star: float, plan: PrefixPlan) -> float:
    """Eq 7 with the video prefix count; ``C`` defaults to 1 (bits, log2)."""
    if lambda_star < 0:
        raise ValueError("lambda_star must be >= 0")
    tokens = plan.tx_tokens()
    if tokens <= 0:
        raise ValueError("prefix has no tokens")
    return c * lambda_star / tokens


def sample_k_tx(rng, num_scales: int, *, lo: int = 1) -> int:
    """Eq 4: sample a rate level per step (``lo .. num_scales``)."""
    if not 1 <= lo <= num_scales:
        raise ValueError(f"lo must be in [1, {num_scales}]")
    if hasattr(rng, "integers"):
        return int(rng.integers(lo, num_scales + 1))
    return int(torch.randint(lo, num_scales + 1, (1,), generator=rng).item())


def groupwise_multipliers(low: float = 1.0, mid: float = 1.0, high: float = 1.0) -> tuple[float, float, float]:
    """The low/mid/high refinement factors (validation grid search, Eq 7)."""
    return (low, mid, high)


def refine_lambda_schedule(
    lambda_star: float,
    num_scales: int,
    plan_builder,
    *,
    multipliers: tuple[float, float, float] = (1.0, 1.0, 1.0),
    c: float = 1.0,
) -> dict[int, float]:
    """``λ_k`` for every ``k_tx`` with the groupwise refinement applied."""
    if num_scales < 1:
        raise ValueError("num_scales must be >= 1")
    out: dict[int, float] = {}
    for k_tx in range(1, num_scales + 1):
        group = 0 if k_tx <= 4 else (1 if k_tx <= 9 else 2)
        out[k_tx] = multipliers[group] * lambda_k(c, lambda_star, plan_builder(k_tx))
    return out


# ----------------------------------------------------------------------
# frozen AR interface
# ----------------------------------------------------------------------
@dataclass
class TeacherForcedFrame:
    """AR output for one target frame (teacher forcing)."""

    logits_by_cell: dict[Cell, torch.Tensor]  # (B,N,d_bits,2)
    hidden: dict[str, torch.Tensor] | None = None

    def __post_init__(self) -> None:
        if not self.logits_by_cell:
            raise ValueError("empty logits_by_cell")
        for cell, logits in self.logits_by_cell.items():
            if logits.ndim != 4 or logits.shape[-1] != 2:
                raise ValueError(
                    f"logits {cell} must be (B,N,d,2), got {tuple(logits.shape)}"
                )


class FrozenAR(Protocol):
    def __call__(self, codes: ClipCodes, target_frame: int) -> TeacherForcedFrame: ...


def temporal_infinity_frame(
    model,
    text,
    codes: ClipCodes,
    target_frame: int,
    *,
    cache: dict | None = None,
) -> TeacherForcedFrame:
    """Adapter to ``wavear.infinity_trunk.TemporalInfinity`` (AR v0).

    ``forward_window`` returns ``logits (B,L,2*d_bits)`` (see
    ``wavear.train.bit_cross_entropy``); this slices per cell and reshapes to
    ``(B,N,d,2)``.  The past-frame hidden comes from ``cache`` built by the AR
    group; ``codes`` must come from the **current** tokenizer.
    """
    logits, hidden, layout = model.forward_window(
        codes, text, frames=(target_frame,), cache=cache
    )
    if logits.ndim != 3 or logits.shape[-1] % 2:
        raise ValueError(f"AR logits must be (B,L,2d), got {tuple(logits.shape)}")
    depth = logits.shape[-1] // 2
    out: dict[Cell, torch.Tensor] = {}
    for k in range(model.grid.num_scales):
        cell = (k, target_frame)
        count = layout.grid.cell_tokens(k)
        out[cell] = logits[:, layout.token_slice(cell)].reshape(
            logits.shape[0], count, depth, 2
        )
    return TeacherForcedFrame(logits_by_cell=out)


# ----------------------------------------------------------------------
# objective
# ----------------------------------------------------------------------
@dataclass
class MrtcWeights:
    """Weights of ``L_dist`` (no entropy / GAN in T4; see DESIGN_REPLY §1)."""

    l1: float = 1.0
    perc: float = 0.0
    latent: float = 0.0
    temporal_l1: float = 0.0
    temporal_perc: float = 0.0
    temporal_latent: float = 0.0

    def check(self) -> None:
        for name in ("l1", "perc", "latent", "temporal_l1", "temporal_perc", "temporal_latent"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} weight must be >= 0")
        if not any(getattr(self, name) for name in (
            "l1", "perc", "latent", "temporal_l1", "temporal_perc", "temporal_latent"
        )):
            raise ValueError("all L_dist weights are zero")


@dataclass
class MrtcTerms:
    total: torch.Tensor
    dist: torch.Tensor
    rate_bits: torch.Tensor
    lambda_k: float
    parts: dict[str, float] = field(default_factory=dict)
    suffix_bits: dict[Cell, torch.Tensor] = field(default_factory=dict)


class MrtcObjective:
    """One MRTC step on one target frame (AR frozen, suffix hard top-1)."""

    def __init__(
        self,
        vae,
        schedule: tuple[tuple[int, int, int], ...],
        *,
        temporal: bool = False,
        perceptual: Perceptual | None = None,
        i_period: int | None = None,
        ctx: int = 4,
        c: float = 1.0,
    ) -> None:
        self.vae = vae
        self.schedule = schedule
        self.temporal = temporal
        self.perceptual = perceptual
        self.i_period = i_period
        self.ctx = ctx
        self.c = c

    # ------------------------------------------------------------------
    def decode_frames(self, plan: PrefixPlan, target: int) -> tuple[int, ...]:
        """GOP start .. target, truncated to ``ctx`` frames of context."""
        if not 0 <= target < plan.frames:
            raise ValueError(f"target {target} outside [0, {plan.frames})")
        period = plan.frames if self.i_period is None else self.i_period
        gop_start = (target // period) * period
        start = max(gop_start, target - self.ctx)
        return tuple(range(start, target + 1))

    def suffix_q(
        self, ar: TeacherForcedFrame, plan: PrefixPlan, target: int
    ) -> dict[Cell, torch.Tensor]:
        """Hard top-1 suffix codes; always detached (Eq 5)."""
        out: dict[Cell, torch.Tensor] = {}
        for cell in plan.suffix_cells(target):
            if cell not in ar.logits_by_cell:
                raise KeyError(f"AR did not produce logits for suffix cell {cell}")
            bits = ar.logits_by_cell[cell].argmax(dim=-1).detach()
            _, h, w = self.schedule[cell[0]]
            out[cell] = bits_to_codes(self.vae.quantizer, bits, h, w).detach()
        return out

    # ------------------------------------------------------------------
    def step(
        self,
        *,
        codes: ClipCodes,
        target_frame: int,
        ar: TeacherForcedFrame,
        gt_frames: torch.Tensor,
        plan: PrefixPlan,
        lambda_star: float,
        weights: MrtcWeights,
        latent_target: torch.Tensor | None = None,
        lambda_override: float | None = None,
    ) -> MrtcTerms:
        weights.check()
        if gt_frames.ndim != 5 or gt_frames.shape[2] != plan.frames:
            raise ValueError(
                f"gt_frames must be (B,3,{plan.frames},H,W), got {tuple(gt_frames.shape)}"
            )
        suffix_bits = {
            cell: ar.logits_by_cell[cell].argmax(dim=-1).detach()
            for cell in plan.suffix_cells(target_frame)
        }
        q_mix = dict(codes.q_by_cell)
        q_mix.update(self.suffix_q(ar, plan, target_frame))

        window = self.decode_frames(plan, target_frame)
        mixed = ClipCodes(
            q_by_cell=q_mix,
            bits_by_cell=dict(codes.bits_by_cell),
            scale_schedule=self.schedule,
        )
        summed = sum_codes_from_cells(mixed, frames=window)
        recon = decode(self.vae, summed, temporal=self.temporal)
        gt = gt_frames[:, :, list(window)]
        local = window.index(target_frame)
        target_gt = gt[:, :, local : local + 1]
        target_rec = recon[:, :, local : local + 1]

        parts: dict[str, float] = {}
        dist = target_rec.new_zeros(())
        if weights.l1:
            value = (target_gt - target_rec).abs().mean()
            dist = dist + weights.l1 * value
            parts["l1"] = float(value.detach().item())
        if weights.perc:
            if self.perceptual is None:
                raise ValueError("perc weight > 0 requires a Perceptual metric")
            value = self.perceptual(target_rec, target_gt)
            dist = dist + weights.perc * value
            parts["perc"] = float(value.detach().item())
        if weights.latent:
            if latent_target is None:
                raise ValueError("latent weight > 0 requires latent_target")
            value = (
                summed[:, :, local] - latent_target[:, :, target_frame]
            ).pow(2).mean()
            dist = dist + weights.latent * value
            parts["latent"] = float(value.detach().item())
        if weights.temporal_l1 or weights.temporal_perc or weights.temporal_latent:
            terms = temporal_loss(
                gt,
                recon,
                perceptual=self.perceptual,
                latent_gt=None if latent_target is None else latent_target[:, :, list(window)],
                latent_rec=summed,
                w_l1=weights.temporal_l1,
                w_perc=weights.temporal_perc,
                w_latent=weights.temporal_latent,
            )
            dist = dist + terms["temporal"]
            for key in ("temporal_l1", "temporal_perc", "temporal_latent"):
                parts[key] = float(terms[key].detach().item())

        rate = rate_bits_from(ar.logits_by_cell, codes.bits_by_cell, plan, target_frame)
        lam = (
            lambda_k(self.c, lambda_star, plan)
            if lambda_override is None
            else float(lambda_override)
        )
        total = dist + lam * rate
        parts["dist"] = float(dist.detach().item())
        parts["rate_bits"] = float(rate.detach().item())
        parts["lambda_k"] = lam
        parts["total"] = float(total.detach().item())
        return MrtcTerms(
            total=total,
            dist=dist,
            rate_bits=rate,
            lambda_k=lam,
            parts=parts,
            suffix_bits=suffix_bits,
        )
