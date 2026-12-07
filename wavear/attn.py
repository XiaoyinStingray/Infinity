"""Block-causal attention: same-frame, scale-causal, no dense mask.

Our attention mask is *exactly* "token i may attend to the contiguous prefix
ending at its own scale block": cells arrive in frame-major, scale-major order,
so scale ``k``'s tokens own ``[start_k, start_k + N_k)`` and everything before
``start_k + N_k`` is allowed -- no masking during the attention call at all.

That makes one ``scaled_dot_product_attention`` call per scale block over a KV
prefix, which costs ``sum_k N_k * prefix_k`` (the block-sparse lower bound)
instead of ``L^2``.

Why not flex_attention: on this torch build the *uncompiled* flex path
materialises dense scores in both directions (its backward literally calls
``sdpa_dense_backward`` and multiplies a dense ``softmax_scores``), so a
10,936-token frame with 16 heads needs ~7.6 GiB per frame -- that is what OOMed
two A800 runs.  ``torch.compile`` gave ``BackendCompilerFailed: inductor``.
SDPA needs neither.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BlockCausalAttn(nn.Module):
    """``q``/``k``/``v`` are ``(B, H, L, head_dim)``; blocks are contiguous."""

    def __init__(self, block_sizes: tuple[int, ...]) -> None:
        super().__init__()
        sizes = tuple(int(n) for n in block_sizes)
        if not sizes or any(n <= 0 for n in sizes):
            raise ValueError(f"bad block sizes {sizes}")
        ends = []
        total = 0
        for n in sizes:
            total += n
            ends.append(total)
        self.ends = tuple(ends)
        self.length = total

    def forward(self, q, k, v, scale=None):  # noqa: ANN001 - Infinity attn_fn contract
        batch, heads, length, _ = q.shape
        if length != self.length:
            raise ValueError(f"attention got L={length}, expected {self.length}")
        q = q.to(v.dtype)
        k = k.to(v.dtype)
        starts = (0,) + self.ends[:-1]
        outs = []
        for start, end in zip(starts, self.ends):
            outs.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, :end], v[:, :, :end], scale=scale
                )
            )
        return torch.cat(outs, dim=2)

    def extra_repr(self) -> str:
        return f"blocks={len(self.ends)} length={self.length}"
