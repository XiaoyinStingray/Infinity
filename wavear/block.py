"""Copy of ``CrossAttnBlock.forward`` with a seam after self-attention.

Why this exists
---------------
The adapter must run between self-attention and FFN (PLAN §2.5).  A forward
hook on ``block.sa`` does that, but it is **incompatible with
``torch.utils.checkpoint``**: the recompute happens during backward, after the
hook context was exited, so the recomputed graph differs and torch raises
``CheckpointError: A different number of tensors was saved``.

So the production path calls this function instead: it is a verbatim copy of
``infinity/models/basic.py:CrossAttnBlock.forward`` with ``after_sa`` inserted
right after the self-attention output.  Nothing in ``infinity/`` is modified.

``after_sa(h_sa) -> h_sa'`` gets the post-SA hidden of the **whole sequence**
and returns the same shape; the adapter updates only its query cells.
With ``after_sa=None`` this reproduces the stock block, which is what the
I-frame bit-comparison (``g121_check --step iframe``) checks.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def cross_attn_block(
    block,
    x: torch.Tensor,
    cond_BD: torch.Tensor,
    ca_kv,
    *,
    attn_fn=None,
    scale_schedule=None,
    rope2d_freqs_grid=None,
    scale_ind: int = 0,
    after_sa=None,
    checkpoint_sa: bool = False,
):
    """Run one ``CrossAttnBlock``; ``after_sa`` sits between SA and the residual."""
    with torch.cuda.amp.autocast(enabled=False):
        if block.shared_aln:
            gamma1, gamma2, scale1, scale2, shift1, shift2 = (block.ada_gss + cond_BD).unbind(2)
        else:
            gamma1, gamma2, scale1, scale2, shift1, shift2 = block.ada_lin(cond_BD).view(
                -1, 1, 6, block.C
            ).unbind(2)

    def sa_call(h_sa):
        return block.sa(h_sa, None, attn_fn, scale_schedule, rope2d_freqs_grid)

    fused = block.fused_norm_func is not None
    if not fused:
        x_sa = block.ln_wo_grad(x.float()).mul(scale1.add(1)).add_(shift1)
    else:
        x_sa = block.fused_norm_func(
            C=block.C, eps=block.norm_eps, x=x, scale=scale1, shift=shift1
        )

    if checkpoint_sa and after_sa is not None and torch.is_grad_enabled() and x_sa.requires_grad:
        # checkpoint SA **and** the adapter together: both are pure functions of
        # (x_sa, step), so the recompute is identical
        h_sa = checkpoint(lambda inp: after_sa(sa_call(inp)), x_sa, use_reentrant=False)
    else:
        h_sa = sa_call(x_sa)
        if after_sa is not None:
            h_sa = after_sa(h_sa)

    x = x + block.drop_path(h_sa.mul_(gamma1))
    x = x + block.ca(block.ca_norm(x), ca_kv).float().mul_(block.ca_gamma)

    if not fused:
        x = x + block.drop_path(
            block.ffn(block.ln_wo_grad(x.float()).mul(scale2.add(1)).add_(shift2)).mul(gamma2)
        )
    else:
        x = x + block.drop_path(
            block.ffn(
                block.fused_norm_func(
                    C=block.C, eps=block.norm_eps, x=x, scale=scale2, shift=shift2
                )
            ).mul(gamma2)
        )
    return x
