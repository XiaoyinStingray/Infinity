"""P-only LoRA on the frozen trunk (``PLAN_r03`` §2.3).

Why not ``nn.Linear`` wrappers
------------------------------
Infinity's self-attention computes qkv with

```python
qkv = F.linear(input=x, weight=self.mat_qkv.weight,
               bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
```

(``infinity/models/basic.py:309``), i.e. it reads ``mat_qkv.weight`` **directly**
and builds the bias itself.  Replacing ``mat_qkv`` with an ``nn.Linear`` that has
an extra branch would therefore be ignored, and swapping ``.weight`` around the
forward is not checkpoint-safe (see next section).  So we replace ``mat_qkv``
with :class:`WeightWithLoRA`, an object whose ``.weight`` *property* returns
``base.weight + B @ A * scale``.

Why not swap ``.weight`` around the forward
-------------------------------------------
``torch.utils.checkpoint`` re-runs the block during backward (720p needs the
per-block checkpointing; see ``wavear/block.py``).  A mutated weight is restored
by then, so the recompute would evaluate a different function and torch raises
``CheckpointError`` / silently wrong grads.  A property recomputes the same
delta from the same ``A``/``B`` tensors, which did not change during backward.

Bit-identity with ``enabled=False``
-----------------------------------
An I frame must be bit-identical to the frozen model (``PLAN_r03`` §2.3 hard
constraint).  ``enabled=False`` returns the *original Parameter object*
(``base.weight``) and the patched ``ffn``/``proj`` forward calls the original
bound method, so nothing is added and no different kernel is chosen.

Initialisation: ``B = 0`` -> ``delta == 0``, so a P frame at step 0 is also
bit-identical to the base model.  That is what makes the ``L_rate``/``L_rec``
numbers at step 0 comparable with the 2D probe.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAPack(nn.Module):
    """``ΔW = B @ A * (alpha / rank)`` for one frozen weight."""

    def __init__(self, out_features: int, in_features: int, rank: int = 16, alpha: int = 32):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.scale = self.alpha / self.rank
        self.A = nn.Parameter(torch.empty(self.rank, self.in_features))
        # B = 0 -> delta = 0 at init (plan §2.3); A gets the standard init so the
        # first gradient is not degenerate.
        self.B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.enabled = True

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale

    def extra_repr(self) -> str:
        return (
            f"rank={self.rank} alpha={self.alpha} "
            f"({self.out_features}x{self.in_features}) enabled={self.enabled}"
        )


class WeightWithLoRA(nn.Module):
    """Stand-in for ``nn.Linear`` when only ``.weight`` is consumed.

    ``infinity``'s ``SelfAttention`` uses ``self.mat_qkv.weight`` inside
    ``F.linear`` and never calls the module, so an object with a ``weight``
    property is enough (and is checkpoint-safe).
    """

    def __init__(self, base: nn.Linear, pack: LoRAPack):
        super().__init__()
        self.base = base
        self.pack = pack

    @property
    def weight(self) -> torch.Tensor:
        if not self.pack.enabled:
            return self.base.weight
        return self.base.weight + self.pack.delta()

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):  # pragma: no cover - never called by infinity
        raise RuntimeError(
            "WeightWithLoRA.forward is not used; infinity reads .weight directly"
        )


def attach_qkv(sa: nn.Module, pack: LoRAPack) -> nn.Module:
    """Replace ``sa.mat_qkv`` with a LoRA-aware weight holder."""
    mat = getattr(sa, "mat_qkv", None)
    if not isinstance(mat, nn.Linear):
        raise AttributeError("self-attention has no nn.Linear mat_qkv")
    if mat.out_features != pack.out_features or mat.in_features != pack.in_features:
        raise ValueError(
            f"pack {pack.out_features}x{pack.in_features} does not match "
            f"mat_qkv {mat.out_features}x{mat.in_features}"
        )
    sa.mat_qkv = WeightWithLoRA(mat, pack)
    return sa.mat_qkv


def attach_linear(linear: nn.Linear, pack: LoRAPack) -> LoRAPack:
    """Patch an ``nn.Linear``'s instance ``forward`` with the LoRA branch."""
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"attach_linear needs nn.Linear, got {type(linear).__name__}")
    if linear.weight.shape != (pack.out_features, pack.in_features):
        raise ValueError(
            f"pack {pack.out_features}x{pack.in_features} does not match "
            f"{tuple(linear.weight.shape)}"
        )
    base_forward = linear.forward

    def forward(x, _linear=linear, _pack=pack, _base=base_forward):
        # disabled -> the exact original call, same kernels, same bits
        if not _pack.enabled:
            return _base(x)
        return F.linear(x, _linear.weight + _pack.delta(), _linear.bias)

    linear.forward = forward
    return pack


def ffn_linears(ffn: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Every ``nn.Linear`` inside an Infinity FFN (``fc1``/``fc2`` or SwiGLU)."""
    if getattr(ffn, "fused_mlp_func", None) is not None:
        # the fused kernel reads .weight itself; a forward patch would be ignored
        raise RuntimeError(
            "fused_mlp is enabled; LoRA cannot be injected without editing the kernel"
        )
    out: list[tuple[str, nn.Linear]] = []
    for name, module in ffn.named_modules():
        if isinstance(module, nn.Linear):
            out.append((name or "self", module))
    if not out:
        raise RuntimeError("FFN exposes no nn.Linear to attach LoRA to")
    return out


@contextmanager
def lora_enabled(packs: Iterable[LoRAPack], enabled: bool = True):
    """``with lora_enabled(packs, False):`` -> the frozen base weights, bit for bit."""
    packs = tuple(packs)
    previous = [pack.enabled for pack in packs]
    try:
        for pack in packs:
            pack.enabled = bool(enabled)
        yield
    finally:
        for pack, before in zip(packs, previous):
            pack.enabled = before


def build_lora(
    blocks,
    *,
    rank: int = 16,
    alpha: int = 32,
    layers: Iterable[int] | None = None,
) -> "nn.ModuleDict":
    """Attach qkv/proj/ffn LoRA to every block; return the packs as a ModuleDict.

    The packs live in the *wrapper* (keys ``b<layer>_<slot>``), not inside the
    trunk, so no ``state_dict`` key of the frozen model changes and
    ``save_new_parameters`` / ``load_new_parameters`` keep working unchanged.
    """
    blocks = list(blocks)
    depth = len(blocks)
    layers = tuple(range(depth)) if layers is None else tuple(sorted(layers))
    for layer in layers:
        if not 0 <= layer < depth:
            raise IndexError(f"layer {layer} outside 0..{depth - 1}")

    packs = nn.ModuleDict()
    for layer in layers:
        block = blocks[layer]
        sa = getattr(block, "sa", None) or getattr(block, "attn", None)
        if sa is None:
            raise AttributeError(f"block {layer} exposes neither .sa nor .attn")

        mat = sa.mat_qkv
        if isinstance(mat, WeightWithLoRA):
            raise RuntimeError(f"block {layer} already has qkv LoRA")
        pack = LoRAPack(mat.out_features, mat.in_features, rank=rank, alpha=alpha)
        attach_qkv(sa, pack)
        packs[f"b{layer}_qkv"] = pack

        proj = getattr(sa, "proj", None)
        if not isinstance(proj, nn.Linear):
            raise AttributeError(f"block {layer} self-attention has no nn.Linear proj")
        pack = LoRAPack(proj.out_features, proj.in_features, rank=rank, alpha=alpha)
        attach_linear(proj, pack)
        packs[f"b{layer}_proj"] = pack

        for name, linear in ffn_linears(block.ffn):
            pack = LoRAPack(linear.out_features, linear.in_features, rank=rank, alpha=alpha)
            attach_linear(linear, pack)
            # ModuleDict keys cannot contain "." -> "ffn0" / "ffn2"
            packs[f"b{layer}_ffn{name}"] = pack
    return packs
