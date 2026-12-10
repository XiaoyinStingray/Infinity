"""E2 suffix head: a one-step conditional denoiser over the latent.

Not a pixel model and not a decoder: input and output are at the frozen VAE's
latent resolution (32 x 45 x 80 for 720p).  One step, deterministic given the
noise level sigma, causal in the sense that its conditions are the transmitted
coarse code-sum, the AR confidence and (optionally) the previous refined latent.

Two operating modes, same weights and same capacity:

```text
residual (SDH)  out = c_ar + gate * (x0_hat - c_ar)      # keep the AR structure
replace  (A7)   out = c_tx + gate * (x0_hat - c_tx)      # regenerate the suffix
```

`gate` is a learned per-pixel map (PLAN §4.2: learned soft gate, never a hard
entropy threshold).  Condition dropout is handled by the trainer zeroing the
confidence channels, so one checkpoint can be evaluated blind (A1) or
conditioned (A2/A3) -- that is the whole point of the A-arms.

Deliberately small: ~2-4 M parameters.  It is a *real* conditional denoiser
(noise -> one Euler step), just not a 100 M transformer; E2 compares arms at
equal capacity, so the absolute size is not the variable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigma_embedding(sigma: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of a scalar sigma in [0, 1] -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=sigma.device) / max(half - 1, 1)
    )
    args = sigma.reshape(-1, 1) * 1000.0 * freqs.reshape(1, -1)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMBlock(nn.Module):
    def __init__(self, width: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(cond_dim, width * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.conv1(F.silu(self.norm(x) * (1 + scale) + shift))
        return x + self.conv2(F.silu(h))


class SuffixHead(nn.Module):
    """Predicts x0 (the clean latent) from a noisy latent and a condition stack."""

    def __init__(
        self,
        *,
        latent_ch: int = 32,
        width: int = 96,
        blocks: int = 5,
        conf_ch: int = 2,
        use_ar: bool = True,
        use_prev: bool = False,
        gate_width: int = 32,
    ) -> None:
        super().__init__()
        self.use_ar = use_ar
        self.use_prev = use_prev
        cond_in = latent_ch * (1 + int(use_ar) + int(use_prev)) + conf_ch
        self.cond_proj = nn.Conv2d(cond_in, width, 3, padding=1)
        self.x_proj = nn.Conv2d(latent_ch, width, 3, padding=1)
        self.blocks = nn.ModuleList(FiLMBlock(width, width) for _ in range(blocks))
        self.out = nn.Conv2d(width, latent_ch, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # learned soft gate over confidence + coarse content
        self.gate = nn.Sequential(
            nn.Conv2d(conf_ch + latent_ch, gate_width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(gate_width, 1, 3, padding=1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, 1.0)  # start pass-through

    def forward(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        base: torch.Tensor,
        c_tx: torch.Tensor,
        conf: torch.Tensor,
        c_ar: torch.Tensor | None = None,
        prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [c_tx]
        if self.use_ar:
            if c_ar is None:
                raise ValueError("use_ar=True but c_ar is None")
            parts.append(c_ar)
        if self.use_prev:
            if prev is None:
                raise ValueError("use_prev=True but prev is None")
            parts.append(prev)
        parts.append(conf)
        cond = self.cond_proj(torch.cat(parts, dim=1))
        h = self.x_proj(x_t) + cond
        emb = sigma_embedding(sigma, h.shape[1])
        for block in self.blocks:
            h = block(h, emb)
        # delta on the trusted base: at init (out=0) the head is a no-op
        x0 = base + self.out(F.silu(h))
        gate = torch.sigmoid(self.gate(torch.cat([conf, c_tx], dim=1)))
        return x0, gate


def corrupt(c_gt: torch.Tensor, base: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Noisy start point ``x_t = (1-s)*base + s*noise``.

    ``base`` is what the decoder already trusts:

    * residual (SDH): the AR's full code-sum -> the head only moves the AR's error;
    * replace  (A7) : the transmitted coarse code-sum -> the head draws the suffix.

    The head predicts ``x0`` directly (``x0 = x_t + out(h)``), so training is a
    plain x0-prediction loss and inference is exactly one evaluation at the
    fixed sigma used here.  No velocity field is claimed.
    """
    s = sigma.reshape(-1, 1, 1, 1)
    return (1.0 - s) * base + s * torch.randn_like(base)


def x0_from_x_t(x_t: torch.Tensor, head_delta: torch.Tensor) -> torch.Tensor:
    """The head is x0-parameterised: one additive step, no iteration."""
    return x_t + head_delta
