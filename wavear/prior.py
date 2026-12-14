"""The differential reference (r04 M1; r05 keeps it, M2 is gone).

The r03 reference entered the network as ``tanh(alpha) * short``: a 2--3%
perturbation of ``embed(same)`` that has an *upper bound of 1* on its gain and
was measured at ``~0.08``.  Turning a 2--3% input perturbation into the
``|logit| ~ 6.9`` needed for ``p = 0.999`` is two orders of magnitude, and no
part of the r03 path was ever asked to provide it.  r04 splits the job:

``ResAdapter`` (M1, hidden side)
    ``x += f([x, embed(ref_s), embed(ref_l), embed(corr)])`` per P cell, last
    layer zero-initialised.  Step-0 identity, and a *nonlinear* readout of the
    exact reference instead of a 5% additive blur.  No gate ceiling.

r05 removes the r04 logits-side prior (``ResidPrior``) entirely: the P-frame
target became a *residual* bit ``d = b XOR b_prev``, so "copy" is expressed by
the model's own ``p(d=0)`` and needs no gate, threshold or calibration.
"""

from __future__ import annotations

import math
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


class FlipCorrection(nn.Module):
    """r05 ``g_phi``: the *content-dependent* flip log-odds correction.

    The parameter-free swap in ``TemporalInfinity._apply_p_bias`` makes
    ``p(d) = p(b XOR b_prev)`` exactly, which is well calibrated but also means
    ``CE(d) = -log p(b)`` pointwise: the head's gradient there is identical to
    r03's, so it learns nothing about *whether a bit flips*.  This module is the
    only path with a direct gradient to that question: it reads the cell's hidden
    (which carries ``ref_s``/``corr`` through M1) plus the reference embedding and
    outputs one log-odds offset per token.

    Last layer zero-initialised, so step 0 is bit-identical to the swap alone
    (I1) and the correction opens up within a few steps instead of waiting for a
    gradient to crawl through 32 frozen blocks.
    """

    def __init__(self, dim: int, hidden: int | None = None) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = dim
        self.hidden = int(hidden or max(dim // 4, 8))
        self.fc1 = nn.Linear(2 * dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.last_absmean: float = 0.0

    def forward(self, hidden: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """``(B, N, C)`` hidden + ``(B, N, C)`` reference -> ``(B, N, 1)``."""
        if hidden.shape != ref.shape:
            raise ValueError(
                f"hidden {tuple(hidden.shape)} vs ref {tuple(ref.shape)}"
            )
        out = self.fc2(F.gelu(self.fc1(torch.cat([hidden, ref], dim=-1))))
        if self.training:
            with torch.no_grad():
                self.last_absmean = float(out.detach().abs().mean())
        return out

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden={self.hidden}"
