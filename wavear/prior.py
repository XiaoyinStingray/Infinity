"""r04: the differential reference, in two halves.

The r03 reference entered the network as ``tanh(alpha) * short``: a 2--3%
perturbation of ``embed(same)`` that has an *upper bound of 1* on its gain and
was measured at ``~0.08``.  Turning a 2--3% input perturbation into the
``|logit| ~ 6.9`` needed for ``p = 0.999`` is two orders of magnitude, and no
part of the r03 path was ever asked to provide it.  r04 splits the job:

``ResAdapter`` (M1, hidden side)
    ``x += f([x, embed(ref_s), embed(ref_l), embed(corr)])`` per P cell, last
    layer zero-initialised.  Step-0 identity, and a *nonlinear* readout of the
    exact reference instead of a 5% additive blur.  No gate ceiling.

``ResidPrior`` (M2, logits side)
    ``logit1 += d, logit0 -= d`` with ``d = s0[k] * w_t * ref_s`` where
    ``ref_s = q_{k,t-1}`` (native scale, no resampling) and ``w_t`` is a
    per-token confidence driven by ``m_t`` (how much the coarser layers moved
    between ``t-1`` and ``t``).  ``s0`` is *calibrated*, not learned: the
    optimal gain is a property of the reference, not of the task.

Why the analytic gain is the whole point: in a static region ``sign(q_{k,t-1})``
**is** ``bits_{k,t}``, so the reference carries the exact answer and the only
thing missing is confidence.  This is skip's benefit without a flag and without
a mode -- and unlike skip it still works where the content moves.

Why ``w_t`` is mandatory: a fixed gain calibrated on the static clip drives
``p`` to 0.05 on a clip where the reference is only ~55% right, i.e. ~4.3 bits
per bit and the rate explodes.  ``m_t`` is available to the decoder (it is built
from codes the decoder already has), so the confidence is legal.

Why ``ref_s`` is *not* resampled: ``bits_to_codes`` is ``bits * 2 - 1`` scaled by
``1/sqrt(d)`` and ``project_out`` is ``Identity`` when ``codebook_dim == dim``
(verified against ``infinity/models/bsq_vae/multiscale_bsq.py``), so every
channel of a native-scale code is exactly ``+-1/sqrt(d)`` and channel ``c`` is
bit ``c``.  Interpolating would turn the hand-written constant into a
content-dependent one and the analytic ``s0`` would be wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


def ref_magnitude(d_bits: int) -> float:
    """``|q|`` of one BSQ channel (``1/sqrt(d)``); the unit of ``m_t`` and ``s0``."""
    return 1.0 / math.sqrt(int(d_bits))


# ----------------------------------------------------------------------
# M1: hidden-side residual adapter
# ----------------------------------------------------------------------
class ResAdapter(nn.Module):
    """``x += fc2(gelu(fc1([x, ref_s, ref_l, corr])))`` on P cells only.

    Zero-initialised output layer, so a freshly built module is exactly the r03
    network.  ``fc1`` gets a gradient from step 1 (through ``fc2``'s weight,
    which is not zero-initialised).
    """

    def __init__(self, dim: int, hidden: int | None = None, streams: int = 3) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = dim
        self.streams = int(streams)
        self.hidden = int(hidden or max(dim // 4, 8))
        # One Linear per input stream instead of one Linear over the concatenation.
        # Mathematically identical (a partitioned matmul plus a single bias), but
        # it removes the (1+streams)*C activation, which is what the backward
        # pulls back from `save_on_cpu` for *every* frame of the window: at W=8 /
        # 720p the 4C concat alone was ~1.4 GiB of the ~2.4 GiB M1 added.
        self.proj = nn.ModuleList(
            [nn.Linear(dim, self.hidden, bias=False) for _ in range(1 + self.streams)]
        )
        self.bias = nn.Parameter(torch.zeros(self.hidden))
        self.fc2 = nn.Linear(self.hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.last_ratio: float = 0.0

    def delta(self, x: torch.Tensor, streams: list[torch.Tensor | None]) -> torch.Tensor:
        """``x`` and every stream are ``(B, N, C)``; ``None`` streams contribute nothing."""
        if len(streams) != self.streams:
            raise ValueError(f"expected {self.streams} streams, got {len(streams)}")
        hidden = self.proj[0](x) + self.bias
        for index, stream in enumerate(streams, start=1):
            if stream is None:
                continue
            if stream.shape != x.shape:
                raise ValueError(
                    f"stream shape {tuple(stream.shape)} != x {tuple(x.shape)}"
                )
            hidden = hidden + self.proj[index](stream.to(x.dtype))
        return self.fc2(F.gelu(hidden))

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden={self.hidden}, streams={self.streams}"


# ----------------------------------------------------------------------
# M2: logits-side analytic prior
# ----------------------------------------------------------------------
@dataclass
class PriorConfig:
    """Everything the prior needs that is *not* a learned weight."""

    num_scales: int
    d_bits: int
    clip: float = 5.0  # |delta| cap -> p <= sigmoid(10) = 0.99995
    use_suffix: bool = True  # also steer the generated cells (argmax only)
    #: suffix gain relative to the tx one.  The suffix is **0 bit**: there is no
    #: code length to minimise there, only distortion, so its optimum is
    #: "make the argmax a copy", i.e. saturate the clamp -- not the CE-optimal
    #: gain (which is tuned to be *less* confident than the base head and would
    #: leave the argmax a coin flip between copy and the base's hallucination).
    suffix_gain: float = 4.0


class ResidPrior(nn.Module):
    """``d = s0[k] * sigmoid(a[k] + b[k] * log1p(m_t)) * ref_s``, added to logits.

    ``m_t = mean_c |corr_t[c]| / |q|`` is the coarser-layer change of this token
    (``corr = codesum(ref, k'<=k-1) - same``); it is 0 in a static region and
    grows with motion, which is what makes one gain work on both clips.

    ``s0`` / ``a`` / ``b`` live in the checkpoint (not in ``calib.json`` only), so
    ``stream + ckpt`` still decodes: I4 is preserved.
    """

    def __init__(self, cfg: PriorConfig) -> None:
        super().__init__()
        if cfg.num_scales < 1:
            raise ValueError("num_scales must be >= 1")
        self.cfg = cfg
        self.num_scales = cfg.num_scales
        self.d_bits = int(cfg.d_bits)
        # zero gain until calibrated: an un-set prior is a no-op, not a guess
        self.s0 = nn.Parameter(torch.zeros(cfg.num_scales))
        #: separate gain for the generated cells (distortion-optimal, see cfg)
        self.s0_suffix = nn.Parameter(torch.zeros(cfg.num_scales))
        self.a = nn.Parameter(torch.zeros(cfg.num_scales))
        self.b = nn.Parameter(torch.ones(cfg.num_scales))
        self.register_buffer("ref_mag", torch.tensor(ref_magnitude(self.d_bits)))
        # diagnostics (never used in the math)
        self.last: dict[str, float] = {}
        self.last_scale: dict[int, dict[str, float]] = {}

    # ------------------------------------------------------------------
    def gate(self, corr: torch.Tensor | None, k: int, shape) -> torch.Tensor:
        """Per-token confidence ``(B, 1, h, w)``; ``corr=None`` -> ``sigmoid(a[k])``.

        The feature is **raw** ``m``, not ``log1p(m)``: the decision this gate has
        to make is "static (m ~ 0.06) vs moving (m ~ 0.16) vs a training window
        (m ~ 0.9)", and ``log1p`` maps the first two to 0.058 / 0.146 -- a 0.09
        gap that a fitted slope of -0.6 cannot separate.  With raw m the same
        sigmoid (a, b from two anchors on val p25/p90) gives 0.90 / 0.09 / ~0.
        """
        if corr is None:
            m = torch.zeros(shape, device=self.s0.device, dtype=self.s0.dtype)
        else:
            m = corr.detach().abs().mean(dim=1, keepdim=True) / self.ref_mag
        return torch.sigmoid(self.a[k] + self.b[k] * m)

    def gain(self, k: int, *, suffix: bool = False) -> torch.Tensor:
        """Per-scale gain: the rate-optimal one for tx cells, the distortion one for suffix.

        ``s0_suffix`` falls back to ``s0`` when it was never calibrated, so an
        old checkpoint keeps its behaviour.
        """
        if suffix and bool(self.cfg.use_suffix) and float(self.s0_suffix[k].abs()) > 0:
            return self.s0_suffix[k]
        return self.s0[k]

    def delta(
        self, ref_s: torch.Tensor, corr: torch.Tensor | None, k: int,
        *, suffix: bool = False,
    ) -> torch.Tensor:
        """Code-space delta ``(B, d, h, w)``; ``|delta| <= cfg.clip``."""
        if ref_s.ndim != 4:
            raise ValueError(f"ref_s must be (B, d, h, w), got {tuple(ref_s.shape)}")
        w = self.gate(corr, k, (ref_s.shape[0], 1, *ref_s.shape[-2:]))
        out = (self.gain(k, suffix=suffix) * w.to(ref_s.dtype)) * ref_s
        return out.clamp(-self.cfg.clip, self.cfg.clip)

    # ------------------------------------------------------------------
    def apply_logits(
        self,
        logits: torch.Tensor,
        layout,
        plan,
        inputs: dict,
        *,
        k_tx: int | None = None,
        token_slice=None,
        scatter=None,
    ) -> torch.Tensor:
        """Add the prior to every P cell of ``logits`` (``(B, L, 2 d_bits)``).

        ``token_slice`` / ``scatter`` are injected by the caller (``layout`` and
        ``model._scatter``) so this module has no dependency on either.
        """
        token_slice = token_slice or layout.token_slice
        if scatter is None:
            from .model import _scatter as scatter  # local: avoids a cycle
        k_tx = plan.k_tx if k_tx is None else k_tx
        updates: list[tuple[slice, torch.Tensor]] = []
        per_scale: dict[int, list[float]] = {}
        for cell in layout.ranges:
            k, t = cell
            if plan.is_i(t):
                continue
            if not self.cfg.use_suffix and k >= k_tx:
                continue
            item = inputs.get(cell)
            ref_s = None if item is None else item.ref_s
            if ref_s is None:
                continue
            delta = self.delta(
                ref_s, getattr(item, "corr", None), k, suffix=(k >= k_tx)
            )
            delta = delta.flatten(2).transpose(1, 2)  # (B, N, d)
            sl = token_slice(cell)
            chunk = logits[:, sl]
            shape = chunk.shape
            pairs = chunk.reshape(shape[0], shape[1], self.d_bits, 2)
            out = torch.stack([pairs[..., 0] - delta, pairs[..., 1] + delta], dim=-1)
            updates.append((sl, out.reshape(shape)))
            stat = per_scale.setdefault(k, [0.0, 0.0, 0])
            stat[0] += float(delta.detach().abs().mean())
            stat[1] += float(self.s0[k].detach())
            stat[2] += 1
        if per_scale:
            self.last_scale = {
                k: {"abs_delta": v[0] / max(v[2], 1), "s0": v[1] / max(v[2], 1)}
                for k, v in per_scale.items()
            }
            self.last = {
                "prior_abs_delta": sum(v["abs_delta"] for v in self.last_scale.values())
                / len(self.last_scale),
                "prior_s0_mean": sum(v["s0"] for v in self.last_scale.values())
                / len(self.last_scale),
            }
        return scatter(logits, updates) if updates else logits

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"num_scales={self.num_scales}, d_bits={self.d_bits}, "
            f"clip={self.cfg.clip}, use_suffix={self.cfg.use_suffix}"
        )


# ----------------------------------------------------------------------
# calibration math (used by tools/calib_resid_prior.py and the unit tests)
# ----------------------------------------------------------------------
def fit_logistic_1d(
    x: torch.Tensor, y: torch.Tensor, *, iters: int = 60, lr: float = 0.5
) -> tuple[float, float]:
    """Fit ``y ~ sigmoid(a + b x)`` by Newton-free gradient descent on the CE.

    ``x`` / ``y`` are 1-D.  Deliberately dependency-free (no sklearn on the
    cluster image) and deterministic (full batch, fixed step count).
    """
    x = x.detach().float().flatten()
    y = y.detach().float().flatten()
    if x.numel() == 0:
        return 0.0, 1.0
    a = torch.zeros((), dtype=torch.float32)
    b = torch.zeros((), dtype=torch.float32)
    for _ in range(int(iters)):
        p = torch.sigmoid(a + b * x)
        g = p - y
        ga = g.mean()
        gb = (g * x).mean()
        a = a - lr * ga
        b = b - lr * gb
    return float(a), float(b)


def calibrate_gain(
    accuracy: float,
    mean_gate: float,
    ref_mag: float,
    *,
    clip: float = 5.0,
    min_p: float = 0.5,
) -> float:
    """``s0`` that makes ``mean p = accuracy`` for the tokens the gate accepts.

    ``p = sigmoid(2 * s0 * w * |q|)`` with a symmetric injection, so
    ``s0 = logit(acc) / (2 * w * |q|)``.  Calibrating to the reference's own
    accuracy (not to a fixed 0.95) is what keeps this consistent with the rate
    gate: at ``acc = 0.995`` a p of 0.95 costs 0.29 bit/bit and can never reach
    "P frame ~ 0 bytes".

    ``acc <= 0.5`` means the copy hypothesis is **wrong** (a sign / code-domain
    bug, not a data property), so the prior is disabled (``s0 = 0``) rather than
    tuned: being confidently wrong is the one outcome a prior must never have.
    """
    acc = float(accuracy)
    if acc <= min_p:
        return 0.0
    acc = min(acc, 1.0 - 1e-6)
    w = max(float(mean_gate), 1e-3)
    mag = max(float(ref_mag), 1e-6)
    logit = math.log(acc / (1.0 - acc))
    s0 = logit / (2.0 * w * mag)
    # never let the cap be reached by the analytic value itself
    return float(min(s0, clip / (w * mag)))


def fit_gain_ce(
    m_t: torch.Tensor,
    hit: torch.Tensor,
    a: float,
    b: float,
    ref_mag: float,
    *,
    clip: float = 5.0,
    iters: int = 80,
) -> float:
    """``s0`` that **minimises the coded bits**, given the fitted gate.

    Matching ``mean p = acc`` is only right when every token has the same gate
    value; with a per-token ``w_t`` the minimum-codelength gain is the minimiser
    of ``E[-log2 p_true]``, which is convex in ``s0`` and solved here by a
    ternary search.  This is the number the rate gate actually measures.
    """
    m_t = m_t.detach().float().flatten()
    hit = hit.detach().float().flatten()
    if m_t.numel() == 0:
        return 0.0
    w = torch.sigmoid(float(a) + float(b) * m_t)
    # `hit` is the fraction of a token's 32 bits that match the reference.  With
    # the symmetric injection, P(the copy bit is right) = sigmoid(2 s0 w |q|), so
    # the cost is **two-sided**: the bits that match cost -log2 p and the ones
    # that do not cost -log2(1-p).  Writing it as -log2 sigmoid(s0 z) with
    # z = 2|q|w(2hit-1) silently drops the wrong side: at hit=0.97 with p=0.999
    # it reports 0.0009 bits/bit instead of the true 0.36, which pushes s0 from
    # ~7 to ~26 and leaves a prior that is confidently wrong on 15% of the bits.
    def ce(s0: float) -> float:
        p = torch.sigmoid(2.0 * float(s0) * ref_mag * w).clamp(1e-6, 1 - 1e-6)
        return float(-(hit * torch.log2(p) + (1.0 - hit) * torch.log2(1.0 - p)).mean())

    lo, hi = 0.0, clip / max(ref_mag * float(w.mean()), 1e-6)
    for _ in range(int(iters)):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if ce(m1) <= ce(m2):
            hi = m2
        else:
            lo = m1
    s0 = 0.5 * (lo + hi)
    if s0 < 1e-6:  # optimum on the boundary: the prior must be off, not epsilon-on
        return 0.0
    return float(s0 if ce(s0) <= ce(0.0) else 0.0)


@dataclass
class CopyStats:
    """Decoder-side read of "is the reference the answer?" (no GT involved)."""

    per_scale: dict[int, float] = field(default_factory=dict)
    tx: float = 0.0
    suffix: float = 0.0
    p_copy: float = 0.0

    def as_dict(self) -> dict[str, float]:
        out = {f"acc_copy_k{k}": v for k, v in self.per_scale.items()}
        out["acc_copy_tx"] = self.tx
        out["acc_copy_suffix"] = self.suffix
        out["p_copy"] = self.p_copy
        return out
