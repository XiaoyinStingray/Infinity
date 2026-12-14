"""Training entry for the v2 temporal AR probe (PLAN §5, D2/D4/D5).

Loss is exactly Infinity's bit-label loss (``trainer.py:196``): reshape the head
output to ``(B, L, d, 2)``, move the class axis in front, per-bit cross entropy,
mean over bits, token-mean over the sequence.

``k_tx`` does **not** enter the forward (the mask and the decode order do not
depend on it): it is sampled per step only to report the rate of the
transmitted set, which is what PLAN §3.1 means by "tx 集合只影响 rate".

The module under training is anything with

```text
forward_window(codes, text, *, frames=None, cache=None) -> (logits, hidden, layout)
```

so the real ``TemporalInfinity`` and a CPU fake are interchangeable; the unit
tests use the fake to pin the loss, slicing, rate accounting and gate logging
without CUDA.

Everything reported goes through :func:`step_metrics` and is appended to
``exp/<run_id>/metrics.jsonl``.  ``RESULT`` is still produced by
``tools/record_run.py`` (AGENTS: the AI does not hand-write numbers).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from contextlib import nullcontext
from typing import Callable, Iterable

import torch
import torch.nn.functional as F

from .grid import Cell, Grid
from .ip import IPPlan
from .layout import VideoLayout
from .slots import ref_slots
from .token import ClipCodes


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 100
    window: int = 9  # W (D2)
    batch: int = 1
    lr: float = 1e-5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    k_tx_choices: tuple[int, ...] = (0, 2, 4, 6)
    geometry: str = "ben"
    seed: int = 0
    log_every: int = 1
    freeze_trunk: bool = True
    loss_on_tx_only: bool = False
    fixed_start: int | None = None  # pin the window (single-batch overfit)
    val_every: int = 0  # 0 = no validation
    tx_weight: float = 1.0  # loss weight of *transmitted* cells
    suffix_weight: float = 1.0  # loss weight of generated (k >= k_tx) cells
    lambda_rec: float = 0.0  # code-sum distortion (PLAN_r03 §4.2)
    lambda_temporal: float = 0.0  # flicker term (PLAN_r03 §4.3)
    lambda_ramp: int = 0  # ramp both lambdas 0 -> target over this many steps
    warmup: int = 0
    cosine: bool = True
    lr_input: float = 0.0  # input adapter / P head copy; 0 -> use lr
    lr_lora: float = 0.0  # LoRA packs; 0 -> use lr
    offload_saved: bool = False  # keep autograd saved tensors in host RAM
    empty_cache: bool = False  # return cached blocks to the driver each step
    k_tx_stages: tuple[tuple[float, tuple[int, ...]], ...] = ()  # (until_fraction, choices)

    # ---- r04 differential reference (PLAN_r04 §3.1/§3.2) -------------------
    residual_input: bool = False  # M1: hidden-side ResAdapter on P cells
    residual_bits: bool = False  # r05: predict d = b XOR b_prev on P frames
    static_win: float = 0.0  # r05 §4.5: fraction of windows tiled to a static clip
    per_token_gate: bool = False  # M3: per-token gate on the additive adapter
    ref_jitter: float = 0.0  # §3.5: flip reference bits with this probability
    lr_resid: float = 0.0  # ResAdapter; 0 -> use lr

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if not self.k_tx_choices:
            raise ValueError("k_tx_choices must not be empty")


# ----------------------------------------------------------------------
# loss / slicing
# ----------------------------------------------------------------------
def bit_cross_entropy(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Per-bit CE, ``(B, L, d_bits)`` in and out.

    ``logits`` is ``(B, L, 2 * d_bits)`` laid out as
    ``[b0_class0, b0_class1, b1_class0, ...]`` (Infinity's ``use_bit_label=1``).
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be (B, L, 2d), got {tuple(logits.shape)}")
    if bits.ndim != 3:
        raise ValueError(f"bits must be (B, L, d), got {tuple(bits.shape)}")
    batch, length, twice = logits.shape
    depth = bits.shape[-1]
    if twice != 2 * depth:
        raise ValueError(f"logits last dim {twice} != 2 * d_bits {2 * depth}")
    return F.cross_entropy(
        logits.reshape(batch, length, depth, 2).permute(0, 3, 1, 2),
        bits.long(),
        reduction="none",
    )


def ideal_bits(logits: torch.Tensor, bits: torch.Tensor) -> float:
    """Sum of ``-log2 p(y_true)`` for the given logits/bits (no entropy coder)."""
    probs = torch.softmax(logits.reshape(*logits.shape[:2], -1, 2), dim=-1)
    true_p = probs.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return float((-torch.log2(true_p)).sum().detach())


def cells_of(layout: VideoLayout) -> tuple[Cell, ...]:
    return tuple(layout.ranges)


def tx_cells(plan: IPPlan, layout: VideoLayout, k_tx: int) -> tuple[Cell, ...]:
    """Cells that would be written to the stream for this ``k_tx``."""
    out: list[Cell] = []
    for t in layout.frames:
        limit = plan.num_scales if plan.is_i(t) else k_tx
        out.extend((k, t) for k in range(limit))
    return tuple(out)


def gather_cells(tensor: torch.Tensor, layout: VideoLayout, cells: Iterable[Cell]) -> torch.Tensor:
    """Concatenate the token slices of ``cells`` (layout order, no gaps)."""
    return torch.cat([tensor[:, layout.token_slice(cell)] for cell in cells], dim=1)


def gather_targets(bits_by_cell: dict[Cell, torch.Tensor], cells: Iterable[Cell]) -> torch.Tensor:
    return torch.cat([bits_by_cell[cell] for cell in cells], dim=1)


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------
def step_metrics(
    *,
    logits: torch.Tensor,
    bits: torch.Tensor,
    layout: VideoLayout,
    plan: IPPlan,
    k_tx: int,
    height: int,
    width: int,
    kv_tokens: int | None = None,
    i_frame: dict | None = None,
    extra: dict | None = None,
) -> dict[str, float]:
    """Loss / accuracy / rate numbers for one step (all floats in bpp units).

    ``i_frame`` carries the I-frame contribution that is outside ``layout``
    (training uses a P-only window; the I frame lives in the prefix cache):
    ``{"tokens": int, "nominal_bits": float, "ideal_bits": float}``.
    The codec bpp (``nominal_bpp`` / ``rate_bpp_ideal``) always includes it;
    ``p_frame_*`` is the P-only proxy and must not be reported as codec bpp.
    """
    bit_loss = bit_cross_entropy(logits, bits)  # (B, L, d)
    token_loss = bit_loss.mean(dim=-1)  # (B, L)
    loss = token_loss.mean()

    pred = logits.reshape(*logits.shape[:2], -1, 2).argmax(dim=-1)
    correct = (pred == bits.long()).float()
    bit_acc = correct.mean()
    token_acc = (correct.min(dim=-1).values > 0).float().mean()

    # ------------------------------------------------------------------
    # Split by role (PLAN_r03 §3): the aggregate bit_acc mixes two very
    # different populations.  Transmitted cells are already in the stream
    # (their accuracy is the entropy model), the suffix is what the decoder
    # has to generate; r02's flattering acc curve came entirely from tx.
    # ------------------------------------------------------------------
    tx_p_cells = tuple(
        (k, t) for t in layout.frames if not plan.is_i(t) for k in range(k_tx)
    )
    suffix_cells_ = tuple(
        (k, t)
        for t in layout.frames
        if not plan.is_i(t)
        for k in range(k_tx, layout.grid.num_scales)
    )

    def _role_stats(cells: tuple[Cell, ...]):
        if not cells:
            return None
        return (
            float(gather_cells(bit_loss, layout, cells).mean()),
            float(gather_cells(correct, layout, cells).mean()),
            float(sum(layout.grid.cell_tokens(cell[0]) for cell in cells)),
        )

    role: dict[str, float] = {}
    for tag, cells in (("tx", tx_p_cells), ("suffix", suffix_cells_)):
        stats = _role_stats(cells)
        if stats is None:
            role[f"tokens_{tag}"] = 0.0
        else:
            role[f"loss_{tag}"], role[f"bit_acc_{tag}"], role[f"tokens_{tag}"] = stats

    # per-scale accuracy/loss: a single bad scale is invisible in the mean
    for k in range(layout.grid.num_scales):
        cells = tuple((k, t) for t in layout.frames if (k, t) in layout.ranges)
        stats = _role_stats(cells)
        if stats is not None:
            role[f"loss_k{k}"], role[f"acc_k{k}"] = stats[0], stats[1]

    # ideal rate of the transmitted set: -log2 p(y_true), no entropy coder
    probs = torch.softmax(logits.reshape(*logits.shape[:2], -1, 2), dim=-1)
    true_p = probs.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    neg_log2 = -torch.log2(true_p)  # (B, L, d)

    p_cells = tuple(c for c in tx_cells(plan, layout, k_tx) if not plan.is_i(c[1]))
    i_cells = tuple(c for c in tx_cells(plan, layout, k_tx) if plan.is_i(c[1]))

    def _sum(cells: tuple[Cell, ...]) -> tuple[float, int]:
        if not cells:
            return 0.0, 0
        if cells == cells_of(layout):
            return (
                float(neg_log2.sum()),
                sum(layout.grid.cell_tokens(cell[0]) for cell in cells),
            )
        return (
            float(gather_cells(neg_log2, layout, cells).sum()),
            sum(layout.grid.cell_tokens(cell[0]) for cell in cells),
        )

    d_bits = bits.shape[-1]
    p_ideal, p_tokens = _sum(p_cells)
    p_nominal = p_tokens * d_bits
    p_pixels = height * width * len(layout.frames)

    if i_cells:
        # The layout itself contains the I frame(s); no separate i_frame needed.
        i_ideal, i_tokens = _sum(i_cells)
        i_nominal = i_tokens * d_bits
        i_from_layout = True
    elif i_frame is not None:
        i_ideal = float(i_frame["ideal_bits"])
        i_nominal = float(i_frame["nominal_bits"])
        i_tokens = int(i_frame["tokens"])
        i_from_layout = False
    else:
        i_ideal, i_nominal, i_tokens, i_from_layout = 0.0, 0.0, 0, False

    # Codec bpp: the I frame + the frames in this layout.
    # * training: I frame + W P frames = the narrow window (denominator W+1);
    # * eval:    I frame + all P frames already in the layout (denominator T).
    window_frames = len(layout.frames) + (1 if (i_frame is not None and not i_from_layout) else 0)
    window_pixels = height * width * window_frames
    window_ideal = p_ideal + i_ideal
    window_nominal = p_nominal + i_nominal

    out = {
        "loss": float(loss),
        "bit_acc": float(bit_acc),
        "token_acc": float(token_acc),
        # ---- codec bpp: includes the I frame ----------------------------
        "rate_bpp_ideal": window_ideal / window_pixels,
        "nominal_bits": window_nominal,
        "nominal_bpp": window_nominal / window_pixels,
        "tx_tokens": float(p_tokens + i_tokens),
        "window_frames": float(window_frames),
        "window_tx_tokens": float(p_tokens + i_tokens),
        "window_nominal_bits": window_nominal,
        "window_nominal_bpp": window_nominal / window_pixels,
        "window_rate_bpp_ideal": window_ideal / window_pixels,
        # ---- P-frame-only proxy: never report as codec bpp -------------
        "p_frame_rate_bpp_ideal": p_ideal / p_pixels,
        "p_frame_nominal_bits": float(p_nominal),
        "p_frame_nominal_bpp": p_nominal / p_pixels,
        "p_frame_tx_tokens": float(p_tokens),
        # ---- I-frame contribution --------------------------------------
        # i_ideal is a *bit count*: keep the raw number, and make the bpp key
        # actually a rate (it used to be mislabelled bits as bpp, review 2026-12-09)
        "i_frame_rate_bits_ideal": float(i_ideal),
        "i_frame_rate_bpp_ideal": i_ideal / (height * width),
        "i_frame_nominal_bits": float(i_nominal),
        "i_frame_tx_tokens": float(i_tokens),
        "tokens": float(layout.num_tokens),
        "k_tx": float(k_tx),
        "frames": float(len(layout.frames)),
    }
    out.update(role)
    if set(layout.frames) == set(range(plan.frames)):
        full_pixels = height * width * plan.frames
        out.update(
            {
                "full_clip_frames": float(plan.frames),
                "full_clip_tx_tokens": float(p_tokens + i_tokens),
                "full_clip_nominal_bits": float(window_nominal),
                "full_clip_nominal_bpp": window_nominal / full_pixels,
                "full_clip_rate_bpp_ideal": window_ideal / full_pixels,
            }
        )
    if kv_tokens is not None:
        out["kv_tokens"] = float(kv_tokens)
        out["kv_per_query_token"] = float(kv_tokens) / max(out["tokens"], 1.0)
    if extra:
        out.update({key: float(value) for key, value in extra.items()})
    return out


def r04_stats(module, logits, *, bits_by_cell, layout, plan, k_tx,
              training_targets=None) -> dict:
    """PLAN_r04 §5 log keys that tell "rate" from "quality" apart.

    * ``acc_copy_{tx,suffix}`` / ``acc_copy_k*`` -- does the model's argmax agree
      with the previous frame's code? (the only legal read of "is it copying")
    * ``corr_over_ref`` -- did the coarse layers move? (M2's confidence input)
    * ``prior_*`` -- the calibrated gain actually in use
    * ``g_p*`` -- the per-token adapter gate (M3); MUST NOT be used to infer copy.
    """
    out: dict[str, float] = {}
    core = core_module(module)
    with torch.no_grad():
        pred = logits.detach().reshape(*logits.shape[:2], -1, 2).argmax(dim=-1)
        hits: dict[str, list[float]] = {"tx": [0.0, 0], "suffix": [0.0, 0]}
        per_k: dict[int, list[float]] = {}
        for cell in layout.ranges:
            k, t = cell
            if plan.is_i(t) or t == 0:
                continue
            prev = bits_by_cell.get((k, t - 1))
            if prev is None:
                continue
            sl = layout.token_slice(cell)
            hit = float((pred[:, sl] == prev.long()).float().mean())
            role = "tx" if k < k_tx else "suffix"
            hits[role][0] += hit
            hits[role][1] += 1
            bucket = per_k.setdefault(k, [0.0, 0])
            bucket[0] += hit
            bucket[1] += 1
        for role, (total, count) in hits.items():
            out[f"acc_copy_{role}"] = total / max(count, 1)
        for k, (total, count) in sorted(per_k.items()):
            out[f"acc_copy_k{k}"] = total / max(count, 1)
        out.update(getattr(core, "last_ref_stats", {}) or {})
        if training_targets is not None:
            probs = torch.softmax(
                logits.detach().reshape(*logits.shape[:2], -1, 2), dim=-1
            )[..., 1]
            for k in sorted({cell[0] for cell in layout.ranges}):
                cells = [c for c in layout.ranges if c[0] == k]
                if not cells:
                    continue
                sl = torch.cat([torch.arange(layout.token_slice(c).start,
                                             layout.token_slice(c).stop,
                                             device=probs.device, dtype=torch.long)
                                for c in cells])
                tgt = torch.cat([training_targets[c] for c in cells], dim=1)
                out[f"flip_k{k}"] = float(tgt.mean())
                out[f"p_d_k{k}"] = float(probs.index_select(1, sl).mean())
        gates = [
            adapter.last_g
            for adapter in getattr(core, "adapters", {}).values()
            if getattr(adapter, "last_g", None)
        ]
        if gates:
            out["g_p50_mean"] = sum(g["g_p50"] for g in gates) / len(gates)
            out["g_p10_min"] = min(g["g_p10"] for g in gates)
            out["g_p90_max"] = max(g["g_p90"] for g in gates)
    return out


def gate_stats(module) -> dict[str, float]:
    """Gate values and the ``||g·ref|| / ||same||`` ratio (PLAN §2.3)."""
    out: dict[str, float] = {}
    module = core_module(module)
    dense = getattr(module, "dense", None)
    if dense is not None:
        with torch.no_grad():
            gate_s = torch.tanh(dense.alpha_s.detach())
            gate_l = torch.tanh(dense.alpha_l.detach())
        out["gate_short_absmax"] = float(gate_s.abs().max())
        out["gate_long_absmax"] = float(gate_l.abs().max())
        ratios = getattr(dense, "last_ratio", {}) or {}
        if ratios:
            out["ref_same_ratio_max"] = float(max(ratios.values()))
            out["ref_same_ratio_mean"] = float(sum(ratios.values()) / len(ratios))
    adapters = getattr(module, "adapters", None)
    if adapters is not None:
        with torch.no_grad():
            gammas = [float(adapter.gamma.detach().abs().max()) for adapter in adapters.values()]
        if gammas:
            out["gamma_absmax"] = max(gammas)
            out["gamma_mean"] = sum(gammas) / len(gammas)
    return out


def count_kv_tokens(grid: Grid, plan: IPPlan, geometry: str) -> int:
    """KV token budget of one P frame (reported next to bpp, PLAN §2.6)."""
    total = 0
    for t in range(plan.frames):
        if plan.is_i(t):
            continue
        for k in range(grid.num_scales):
            slots = ref_slots(grid, plan, (k, t), geometry=geometry)
            total += sum(grid.cell_tokens(slot.cell[0]) for slot in slots)
    return total


# ----------------------------------------------------------------------
# trainable parameters
# ----------------------------------------------------------------------
NEW_PARAM_OWNERS = (
    "dense", "roles", "adapters", "e_time", "e_type", "e_start",
    # r03 tokenizer-interface modules (PLAN_r03 §2.2-§2.4)
    "input_adapter", "p_head", "lora",
    # r04 differential reference (PLAN_r04 §3.1/§3.2)
    "resid_adapter", "p_bias",
)


def core_module(module):
    """Unwrap a DDP/DataParallel wrapper (its attribute proxying is unreliable
    for ``getattr(x, name, None)`` on custom attributes)."""
    import torch.nn as nn

    if isinstance(module, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
        return module.module
    return module


def trainable_parameters(module, freeze_trunk: bool = True):
    """New parameters only when ``freeze_trunk``; otherwise everything."""
    module = core_module(module)
    if not freeze_trunk:
        return [param for param in module.parameters() if param.requires_grad]
    params = []
    seen: set[int] = set()
    for name in NEW_PARAM_OWNERS:
        sub = getattr(module, name, None)
        if sub is None:
            continue
        candidates = [sub] if isinstance(sub, torch.nn.Parameter) else list(sub.parameters())
        for param in candidates:
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            params.append(param)
    trunk = getattr(module, "model", None)
    if trunk is not None:
        # whatever the caller explicitly unfroze (e.g. --train-head) joins in;
        # by default the trunk is fully frozen, so this adds nothing
        for param in trunk.parameters():
            if param.requires_grad and id(param) not in seen:
                seen.add(id(param))
                params.append(param)
    if not params:
        raise RuntimeError("no trainable parameters found; check the module layout")
    return params


P_ONLY_OWNERS = ("input_adapter", "p_head", "lora")


def verify_i_frame_ignores_p_only(module, codes, text, *, frames=(0,)) -> dict:
    """Perturb every P-only module and require the I frame to stay bit-identical.

    This is the cheapest *complete* check of the ``PLAN_r03`` §2.2-§2.4 hard
    constraint: with ``p_frame=False`` the input adapter, the LoRA packs and the
    P head must all be bypassed, so +0.5 on their weights cannot change the I
    frame.  A leak (e.g. a LoRA pack left enabled) shows up as a non-zero delta
    instead of silently shifting the k13/I-only baseline.
    """
    core = core_module(module)
    owners = [name for name in P_ONLY_OWNERS if getattr(core, name, None) is not None]
    if not owners:
        return {"p_only_owners": []}
    with torch.no_grad():
        base, _, _ = core.forward_window(codes, text, frames=frames)
        saved = {}
        for name in owners:
            sub = getattr(core, name)
            for pname, param in sub.named_parameters():
                saved[(name, pname)] = param.detach().clone()
                param.add_(0.5)
        try:
            after, _, _ = core.forward_window(codes, text, frames=frames)
        finally:
            for name in owners:
                sub = getattr(core, name)
                for pname, param in sub.named_parameters():
                    param.copy_(saved[(name, pname)])
    if base.shape != after.shape:
        raise AssertionError(f"I-frame logits changed shape {tuple(base.shape)} -> {tuple(after.shape)}")
    delta = float((after - base).abs().max())
    if delta != 0.0:
        raise AssertionError(
            "I frame depends on P-only parameters (max |Δlogit| = "
            f"{delta:.3e}) -- the frozen image codec is not bit-identical"
        )
    return {
        "p_only_owners": owners,
        "p_only_params": sum(
            p.numel() for name in owners for p in getattr(core, name).parameters()
        ),
        "i_frame_logits_max_delta": delta,
    }


def build_param_groups(module, cfg: TrainConfig) -> list[dict]:
    """Layered learning rates (PLAN_r03 §3).

    The input adapter and P head are small and must adapt the tokenizer
    interface first, so they get the highest lr; LoRA (a low-rank correction of
    frozen weights) is the most sensitive and gets the lowest.
    """
    module = core_module(module)
    lr_input = cfg.lr_input or cfg.lr
    lr_lora = cfg.lr_lora or cfg.lr
    lr_resid = cfg.lr_resid or cfg.lr
    buckets: dict[float, list] = {}
    seen: set[int] = set()
    for name in NEW_PARAM_OWNERS:
        sub = getattr(module, name, None)
        if sub is None:
            continue
        if name in ("input_adapter", "p_head"):
            lr = lr_input
        elif name == "lora":
            lr = lr_lora
        elif name == "resid_adapter":
            lr = lr_resid
        elif name == "p_bias":
            # r05 §4.2: the static entropy table moves with the head
            lr = lr_input
        else:
            lr = cfg.lr
        params = [sub] if isinstance(sub, torch.nn.Parameter) else list(sub.parameters())
        for param in params:
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            buckets.setdefault(float(lr), []).append(param)
    if not buckets:
        raise RuntimeError("no trainable parameter groups; check NEW_PARAM_OWNERS")
    return [
        {"params": params, "lr": lr, "name": f"lr{lr:g}"}
        for lr, params in sorted(buckets.items(), reverse=True)
    ]


# ----------------------------------------------------------------------
# loop
# ----------------------------------------------------------------------
def sample_window(plan: IPPlan, cfg: TrainConfig, generator) -> tuple[int, ...]:
    width = min(cfg.window, plan.p_per_gop)
    if cfg.fixed_start is not None:
        plan.check_window(cfg.fixed_start, width)
        return plan.window_at(cfg.fixed_start, width)
    start = plan.sample_start(width, generator)
    return plan.window_at(start, width)


def parse_layers(text: str | None) -> tuple[int, ...] | None:
    """``"0-23"`` / ``"0,2,4"`` -> layer indices (None = use --adapter-every)."""
    if not text:
        return None
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return tuple(sorted(set(out)))


def parse_k_tx_stages(text: str | None) -> tuple[tuple[float, tuple[int, ...]], ...]:
    """``"0.3:12,10,8;0.7:8,6"`` -> ``((0.3, (12, 10, 8)), (0.7, (8, 6)))``."""
    if not text:
        return ()
    stages = []
    for part in text.replace(";", " ").split():
        until, _, choices = part.partition(":")
        values = tuple(int(x) for x in choices.split(",") if x)
        if not values:
            raise ValueError(f"bad curriculum stage {part!r}")
        stages.append((float(until), values))
    return tuple(sorted(stages))


def lambda_scale(step: int, ramp: int) -> float:
    """0 -> target over ``ramp`` steps (PLAN_r03 §4.4: align the interface first)."""
    if not ramp:
        return 1.0
    return min(1.0, (step + 1) / float(ramp))


def stage_choices(cfg: TrainConfig, progress: float) -> tuple[int, ...]:
    """k_tx choices at this point of training (curriculum), else ``cfg.k_tx_choices``."""
    if not cfg.k_tx_stages:
        return cfg.k_tx_choices
    for until, choices in cfg.k_tx_stages:
        if progress < until:
            return choices
    return cfg.k_tx_stages[-1][1]


def sample_k_tx(cfg: TrainConfig, generator, progress: float = 0.0) -> int:
    choices = stage_choices(cfg, progress)
    if len(choices) == 1:
        return int(choices[0])
    index = int(torch.randint(0, len(choices), (1,), generator=generator).item())
    return int(choices[index])


def assert_first_batch(logits: torch.Tensor, bits: torch.Tensor, layout: VideoLayout) -> None:
    """Gate-0 assertions: bit values, logits shape, target alignment."""
    if bits.min() < 0 or bits.max() > 1:
        raise AssertionError(f"bits must be in {{0,1}}, got [{bits.min()}, {bits.max()}]")
    if logits.shape[:2] != (bits.shape[0], layout.num_tokens):
        raise AssertionError(
            f"logits {tuple(logits.shape)} does not match "
            f"({bits.shape[0]}, {layout.num_tokens})"
        )
    if logits.shape[-1] != 2 * bits.shape[-1]:
        raise AssertionError(
            f"logits last dim {logits.shape[-1]} != 2 * d_bits {2 * bits.shape[-1]}"
        )


def _loss_metrics(
    loss_rate,
    loss_rec,
    loss_temporal,
    cfg,
    grad_norm,
    *,
    start_time: float = 0.0,
    timings: dict | None = None,
) -> dict:
    """Loss split, written only when a term actually exists (no NaN in jsonl)."""
    import time as _time

    out = {
        "loss_rate": float(loss_rate.detach()),
        "lambda_rec": float(cfg.lambda_rec),
        "lambda_temporal": float(cfg.lambda_temporal),
        "grad_norm": float(grad_norm),
        "step_time_s": _time.time() - start_time if start_time else 0.0,
    }
    if loss_rec is not None:
        out["loss_rec"] = float(loss_rec.detach())
    if loss_temporal is not None:
        out["loss_temporal"] = float(loss_temporal.detach())
    if timings:
        out.update(timings)
    return out


def run(
    module,
    codes: ClipCodes,
    text,
    plan: IPPlan,
    grid: Grid,
    cfg: TrainConfig,
    out_dir: str,
    *,
    height: int,
    width: int,
    optimizer=None,
    device: str = "cuda",
    log_fn: Callable[[dict], None] | None = None,
    is_main: bool = True,
    forward_call: Callable | None = None,
    save_path: str | None = None,
    checks: bool = True,
    save_every: int = 0,
    max_minutes: float = 0.0,
    milestones: tuple[int, ...] = (),
    save_dir: str | None = None,
    val_fn: Callable | None = None,
    quantizer=None,
    start_step: int = 0,
    meta: dict | None = None,
) -> list[dict]:
    """Train ``module`` for ``cfg.steps`` steps; append metrics to ``out_dir``.

    ``forward_call`` lets a ``DistributedDataParallel`` wrapper own the forward
    (DDP only hooks ``forward``), and ``is_main`` keeps non-zero ranks from
    writing the metrics file.  ``save_path`` stores the *new* parameters only.
    """
    if is_main:
        os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    generator = torch.Generator().manual_seed(cfg.seed)

    params = trainable_parameters(module, freeze_trunk=cfg.freeze_trunk)
    optimizer = optimizer or torch.optim.AdamW(
        build_param_groups(module, cfg), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = None
    if cfg.warmup or cfg.cosine:
        def _lr_lambda(step_index: int) -> float:
            warm = min(1.0, (step_index + 1) / cfg.warmup) if cfg.warmup else 1.0
            if not cfg.cosine:
                return warm
            progress = min(1.0, step_index / max(cfg.steps - 1, 1))
            return warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    def _mem(tag: str, step: int) -> None:
        if not os.environ.get("WAVEAR_MEM_DEBUG"):
            return
        if torch.cuda.is_available():
            print(
                f"[memdbg] s{step} {tag}: alloc={torch.cuda.memory_allocated()/2**30:.1f} "
                f"reserved={torch.cuda.memory_reserved()/2**30:.1f} "
                f"peak={torch.cuda.max_memory_allocated()/2**30:.1f} GiB",
                flush=True,
            )

    kv_tokens = count_kv_tokens(grid, plan, cfg.geometry)
    history: list[dict] = []
    wall_started = time.time()

    for step in range(int(start_step), cfg.steps):
        started = time.time()
        # The text front-end is cheap; rebuilding it each step keeps the graph
        # per-step.  Reusing one TextCtx would fail on the second backward as
        # soon as the text projections are trainable (Gate-0 unfreeze).
        step_text = text() if callable(text) else text
        _mem("loop-start", step)
        if cfg.empty_cache and torch.cuda.is_available():
            # The allocator reserved 62 GiB of which only 15 was live: the encode
            # of the next step then could not get 14.5 GiB even though 47 GiB was
            # free-but-cached.  Return it to the driver once per step (~0.3 s).
            torch.cuda.empty_cache()
        data_started = time.time()
        step_codes = codes() if callable(codes) else codes
        data_s = time.time() - data_started
        static_win = int(getattr(codes, "static_win", 0))
        _mem("encoded", step)

        # I-frame contribution: it lives outside the P-only window, and the
        # codec bpp must include it (PLAN/INTERFACES §5).  One extra I-frame
        # forward per step; no grad, the frozen image codec is fixed.
        i_started = time.time()
        d_bits = next(iter(step_codes.bits_by_cell.values())).shape[-1]
        i_tokens = grid.tokens_per_frame
        with torch.no_grad():
            if forward_call is not None:
                i_logits, i_layout = forward_call(
                    step_codes, step_text, window=(0,), prefix=()
                )
            else:
                i_logits, _i_h, i_layout = module.forward_window(
                    step_codes, step_text, frames=(0,), prefix=()
                )
            i_bits = gather_targets(step_codes.bits_by_cell, cells_of(i_layout))
            i_ideal = ideal_bits(i_logits, i_bits)
        i_frame = {
            "tokens": int(i_tokens),
            "nominal_bits": float(i_tokens * d_bits),
            "ideal_bits": i_ideal,
        }
        i_frame_s = time.time() - i_started

        window = sample_window(plan, cfg, generator)
        k_tx = sample_k_tx(cfg, generator, progress=step / max(cfg.steps, 1))
        # r05 §4.3: ONE jitter sample per step, shared by the input references and
        # the training target.  Sampling twice would make d inconsistent with
        # what the decoder's b_prev will be (I6).
        step_flip = None
        if cfg.residual_bits and cfg.ref_jitter > 0 and core_module(module).training:
            step_flip = core_module(module).make_ref_flip(step_codes.q_by_cell)

        prefix = tuple(range(0, window[0])) if window[0] > 0 else ()
        fwd_started = time.time()
        # The window's checkpointed block boundaries are ~23 GiB on the card at
        # W=8 x 32 blocks; save_on_cpu keeps those tensors in host RAM and copies
        # them back during backward.  Same math, ~1-2 s of PCIe per step.
        offload = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if cfg.offload_saved and torch.cuda.is_available()
            else nullcontext()
        )
        with offload:
            if forward_call is not None:
                logits, layout = forward_call(
                    step_codes, step_text, window=window, prefix=prefix
                )
            else:
                _extra = {} if step_flip is None else {"ref_flip": step_flip}
                logits, _hidden, layout = module.forward_window(
                    step_codes, step_text, frames=window, prefix=prefix, **_extra
                )
        fwd_s = time.time() - fwd_started
        _mem("forward", step)
        if cfg.residual_bits:
            # r05: the target is d = b XOR b_prev, with b_prev the *same* (maybe
            # jittered) previous frame the model saw as a reference.
            targets = {}
            for cell in cells_of(layout):
                k, t = cell
                prev = step_codes.bits_by_cell[(k, t - 1)] if t > 0 else None
                if prev is None:
                    targets[cell] = step_codes.bits_by_cell[cell]  # I frame: absolute
                    continue
                if step_flip:
                    mask = step_flip[(k, t - 1)].flatten(2).transpose(1, 2)
                    prev = torch.where(mask, 1.0 - prev, prev)
                targets[cell] = (step_codes.bits_by_cell[cell] != prev).to(prev.dtype)
            bits = gather_targets(targets, cells_of(layout))
        else:
            bits = gather_targets(step_codes.bits_by_cell, cells_of(layout))
        if checks and step == 0:
            assert_first_batch(logits, bits, layout)

        if cfg.tx_weight != 1.0 or cfg.suffix_weight != 1.0:
            # r03 reverses r02: the transmitted cells *are* the real rate, so
            # their CE gets full weight; the suffix CE is only a proxy for
            # distortion, which L_rec models directly (PLAN_r03 §3.1/§4.1).
            weights = torch.ones(logits.shape[:2], device=logits.device)
            for cell in cells_of(layout):
                if plan.is_i(cell[1]):
                    continue  # I frames never enter the loss
                sl = layout.token_slice(cell)
                weights[:, sl] = (
                    cfg.tx_weight if cell[0] < k_tx else cfg.suffix_weight
                )
            bce = bit_cross_entropy(logits, bits)  # (B, L, d)
            per_token = bce.mean(dim=-1) * weights
            loss = per_token.sum() / weights.sum().clamp_min(1.0)
        elif cfg.loss_on_tx_only:
            keep = tx_cells(plan, layout, k_tx)
            if not keep:
                raise ValueError(
                    "loss_on_tx_only with an empty transmitted set; widen k_tx_choices"
                )
            loss_bits = bit_cross_entropy(
                gather_cells(logits, layout, keep),
                gather_targets(step_codes.bits_by_cell, keep),
            )
            loss = loss_bits.mean(dim=-1).mean()
        else:
            loss = bit_cross_entropy(logits, bits).mean(dim=-1).mean()

        loss_rate = loss
        loss_rec = None
        loss_temporal = None
        if cfg.lambda_rec > 0 or cfg.lambda_temporal > 0:
            from .rec_loss import (
                code_sums,
                codes_from_logits,
                reconstruction_loss,
                suffix_cells,
                temporal_loss,
            )

            gen_cells = suffix_cells(grid, plan, k_tx, layout.frames)
            gen_prev = None
            if cfg.residual_bits and gen_cells:
                gen_prev = {}
                for cell in gen_cells:
                    k, t = cell
                    prev = step_codes.bits_by_cell[(k, t - 1)]
                    if step_flip:
                        mask = step_flip[(k, t - 1)].flatten(2).transpose(1, 2)
                        prev = torch.where(mask, 1.0 - prev, prev)
                    gen_prev[cell] = prev
            generated = (
                codes_from_logits(quantizer, logits, layout, gen_cells, b_prev=gen_prev)
                if gen_cells
                else {}
            )
            sums = code_sums(step_codes.q_by_cell, grid, layout.frames, generated)
            loss_rec = reconstruction_loss(sums)
            loss_temporal = temporal_loss(sums, layout.frames)
            ramp = lambda_scale(step, cfg.lambda_ramp)
            loss = loss_rate
            if loss_rec is not None:
                loss = loss + ramp * cfg.lambda_rec * loss_rec
            if loss_temporal is not None:
                loss = loss + ramp * cfg.lambda_temporal * loss_temporal

        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _mem("backward", step)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        optimizer.step()
        _mem("opt-step", step)
        if scheduler is not None:
            scheduler.step()

        metrics = step_metrics(
            logits=logits.detach(),
            bits=bits,
            layout=layout,
            plan=plan,
            k_tx=k_tx,
            height=height,
            width=width,
            kv_tokens=kv_tokens,
            i_frame=i_frame,
            extra=_loss_metrics(
                loss_rate,
                loss_rec,
                loss_temporal,
                cfg,
                grad_norm,
                start_time=started,
                timings={
                    "data_s": data_s,
                    "i_frame_s": i_frame_s,
                    "fwd_s": fwd_s,
                    "gpu_peak_gib": (
                        torch.cuda.max_memory_allocated() / 2**30
                        if torch.cuda.is_available()
                        else 0.0
                    ),
                },
            ),
        )
        metrics["static_win"] = float(static_win)
        metrics.update(gate_stats(module))
        metrics.update(
            r04_stats(
                module,
                logits,
                bits_by_cell=step_codes.bits_by_cell,
                layout=layout,
                plan=plan,
                k_tx=k_tx,
                training_targets=targets if cfg.residual_bits else None,
            )
        )
        if val_fn is not None and cfg.val_every and (step + 1) % cfg.val_every == 0:
            metrics.update(val_fn())
        metrics["step"] = step
        history.append(metrics)

        if is_main and log_fn is not None:
            log_fn(metrics)
        if max_minutes and (time.time() - wall_started) / 60.0 > max_minutes:
            print(
                f"[train] wall-clock guard: stopping after {step + 1} steps "
                f"({(time.time() - wall_started) / 60.0:.1f} min)"
            )
            break
        if is_main and step % cfg.log_every == 0:
            with open(metrics_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")

        if is_main and save_dir and (step + 1) in milestones:
            from .infinity_trunk import save_new_parameters

            path = os.path.join(save_dir, f"ckpt_step{step + 1}.pth")
            save_new_parameters(
                core_module(module),
                path,
                extra={**asdict(cfg), **(meta or {})},
                optimizer=optimizer,
                step=step + 1,
            )
            print(f"[train] milestone checkpoint step {step + 1} -> {path}")

    if is_main and save_path:
        from .infinity_trunk import save_new_parameters

        save_new_parameters(
            core_module(module),
            save_path,
            extra={**asdict(cfg), **(meta or {})},
            optimizer=optimizer,
            step=len(history) + int(start_step),
        )
        print(f"[train] saved new parameters to {save_path}")
    return history


# ----------------------------------------------------------------------
# cluster entry (needs VAE + weights + frames; not covered by unit tests)
# ----------------------------------------------------------------------
def static_window(frames: torch.Tensor, generator) -> torch.Tensor:
    """r05 §4.5: tile one frame of the clip into all T slots ("frozen frame").

    Half of these get a 1-2 px shift, which covers the HoneyBee-style slow push.
    This is a *real* kind of content (static / slowly panning shots), not a fake
    label: the GT and the codes agree by construction.
    """
    t = int(frames.shape[0])
    src = int(torch.randint(t, (1,), generator=generator))
    out = frames[src : src + 1].expand(t, *frames.shape[1:]).clone()
    if float(torch.rand(1, generator=generator)) < 0.5:
        dx = int(torch.randint(-2, 3, (1,), generator=generator))
        dy = int(torch.randint(-2, 3, (1,), generator=generator))
        if dx or dy:
            out = torch.roll(out, shifts=(dy, dx), dims=(2, 3))
    return out


def init_p_bias(module, codes_fn, *, clips: int, grid, plan) -> dict:
    """r05 §4.2: per-scale output bias = logit(train flip rate).

    Reads the **train** split only (G5).  The bias is the static entropy table a
    real codec always carries; the network then learns the content-dependent part.
    """
    core = core_module(module)
    if getattr(core, "p_bias", None) is None or clips <= 0:
        return {}
    rates = torch.zeros(grid.num_scales)
    weight = torch.zeros(grid.num_scales)
    for _ in range(int(clips)):
        cc = codes_fn()
        for k in range(grid.num_scales):
            for t in range(1, grid.frames):
                if plan.is_i(t):
                    continue
                b = cc.bits_by_cell[(k, t)]
                prev = cc.bits_by_cell[(k, t - 1)]
                rates[k] += float((b != prev).float().mean())
                weight[k] += 1.0
    rates = rates / weight.clamp_min(1.0)
    bias = torch.logit(rates.clamp(1e-3, 1 - 1e-3))
    with torch.no_grad():
        core.p_bias.copy_(bias.to(core.p_bias.device).unsqueeze(-1).expand_as(core.p_bias))
    return {int(k): float(rates[k]) for k in range(grid.num_scales)}


def _load_images(path: str, height: int, width: int, device: str) -> torch.Tensor:
    """Read a frame folder (``docs/DATA.md``: ``im000.png ...``) -> (1,T,3,H,W).

    PIL is the primary reader (the cluster image ships timm/PIL; cv2 is not
    guaranteed), with a cv2 fallback.
    """
    import glob
    import re

    def natural_key(file: str):
        # im2.png must sort before im10.png (Vimeo_long / progvc use im1..im33)
        parts = re.split(r"(\d+)", os.path.basename(file))
        return [int(part) if part.isdigit() else part.lower() for part in parts]

    files = sorted(
        glob.glob(os.path.join(path, "*.png"))
        + glob.glob(os.path.join(path, "*.jpg"))
        + glob.glob(os.path.join(path, "*.jpeg")),
        key=natural_key,
    )
    if not files:
        raise FileNotFoundError(f"no frames in {path}")

    frames = []
    for file in files:
        try:
            from PIL import Image
            import numpy as np

            with Image.open(file) as image:
                array = np.asarray(image.convert("RGB").resize((width, height), Image.BICUBIC))
        except ImportError:  # pragma: no cover - cv2 only
            import cv2

            image = cv2.imread(file)
            if image is None:
                raise IOError(f"cannot read {file}")
            array = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        frames.append(tensor)
    return torch.stack(frames).unsqueeze(0).to(device)


def _init_ddp(enabled: bool):
    """Return ``(rank, world_size, local_rank)``; init nccl when enabled."""
    if not enabled:
        return 0, 1, 0
    import torch.distributed as tdist

    if not tdist.is_available():
        raise RuntimeError("torch.distributed is not available in this build")
    tdist.init_process_group("nccl")
    rank = tdist.get_rank()
    world = tdist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    return rank, world, local


def main(argv=None) -> int:  # pragma: no cover - cluster only
    import argparse

    from .infinity_trunk import (
        TemporalInfinity,
        build_random_infinity,
        load_infinity_checkpoint,
        load_new_parameters,
        load_warm_start,
        null_label,
        prepare_text,
    )
    from .resolution import H_DIV_W_169, register_169, scales_for
    from .token import scale_schedule

    parser = argparse.ArgumentParser(description="v2 temporal AR probe")
    parser.add_argument("--frames-dir", default=None, help="folder of im000.png ...")
    parser.add_argument("--split-file", default=None, help="frozen progvc720 train/val json")
    parser.add_argument("--dataset-root", default=None, help="progvc720 root (freeze split)")
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    parser.add_argument("--clip-frames", type=int, default=81, help="frames per source clip")
    parser.add_argument("--save-every", type=int, default=0, help="debug: periodic ckpt")
    parser.add_argument("--suffix-weight", type=float, default=1.0,
                        help="CE weight of generated (k>=k_tx) cells; r03 = 0.25")
    parser.add_argument("--lambda-rec", type=float, default=0.0,
                        help="code-sum distortion weight (PLAN_r03 §4.2)")
    parser.add_argument("--lambda-temporal", type=float, default=0.0,
                        help="flicker weight (PLAN_r03 §4.3)")
    parser.add_argument("--lambda-ramp", type=int, default=0,
                        help="ramp lambdas 0 -> target over this many steps")
    parser.add_argument("--lr-input", type=float, default=0.0,
                        help="lr of the input adapter / P head copy (0 -> --lr)")
    parser.add_argument("--lr-lora", type=float, default=0.0,
                        help="lr of the LoRA packs (0 -> --lr)")
    parser.add_argument("--empty-cache", action="store_true",
                        help="empty the CUDA cache once per step (torch keeps 47 GiB cached)")
    parser.add_argument("--offload-saved", action="store_true",
                        help="keep autograd saved tensors in host RAM (32 adapters on 80G)")
    parser.add_argument("--lora-rank", type=int, default=0, help="0 = no LoRA")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--input-adapter", action="store_true",
                        help="P-only MLP before block 0 (PLAN_r03 §2.2)")
    parser.add_argument("--p-head", action="store_true",
                        help="trainable copy of the head, used on P frames only")
    parser.add_argument("--adapter-every", type=int, default=4,
                        help="one temporal adapter every N blocks (1 = all 32)")
    parser.add_argument("--adapter-layers", default=None,
                        help="explicit layer list, e.g. '0-23' (PLAN sec 6 OOM fallback)")
    parser.add_argument("--start-step", type=int, default=None,
                        help="resume the schedule at this step (default: ckpt step)")
    parser.add_argument("--tokenizer-ckpt", default=None,
                        help="T3 package ckpt; empty = stock 2D VAE")
    parser.add_argument("--tokenizer-sha256", default=None,
                        help="pinned digest; a mismatch refuses to run")
    parser.add_argument("--temporal-chunk", type=int, default=2,
                        help="temporal chunk of the inflated 3D Conv (cuDNN workspace)")
    parser.add_argument("--tokenizer-amp", choices=("bf16", "fp32"), default="bf16",
                        help="tokenizer autocast; bf16 is tok_train's own precision "
                             "and ~2x cheaper on the 33-frame encoder")
    parser.add_argument("--verify-i-frame", action="store_true",
                        help="perturb the P-only modules and require a bit-identical I frame")
    parser.add_argument("--no-replace", action="store_true",
                        help="sample clips without replacement (PLAN_r03 §3)")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--no-cosine", action="store_true")
    parser.add_argument("--tx-weight", type=float, default=1.0,
                        help="loss weight of transmitted cells (suffix is always 1.0)")
    parser.add_argument("--k-tx-stages", default=None,
                        help="curriculum, e.g. '0.3:12,10,8 0.7:8,6 1.0:6,4'")
    parser.add_argument("--residual-input", action="store_true",
                        help="r04 M1: hidden-side ResAdapter over ref_s/ref_l/corr (P only)")
    parser.add_argument("--per-token-gate", action="store_true",
                        help="r04 M3: per-token gate on the additive adapter output")
    parser.add_argument("--residual-bits", action="store_true",
                        help="r05: P-frame target is d = b XOR b_prev (PLAN_r05 §2)")
    parser.add_argument("--static-win", type=float, default=0.0,
                        help="r05 §4.5: fraction of windows tiled to a static clip "
                             "(half frozen, half shifted 1-2 px)")
    parser.add_argument("--p-bias-init-clips", type=int, default=8,
                        help="r05 §4.2: clips from the *train* split used for the "
                             "per-scale flip marginal (0 = zeros)")
    parser.add_argument("--ref-jitter", type=float, default=0.0,
                        help="r04 §3.5: probability of flipping a reference bit (0.05)")
    parser.add_argument("--resid-streams", type=int, default=3, choices=(1, 2, 3),
                        help="M1 input streams: 3=[ref_s,ref_l,corr] 2=[ref_s,corr] "
                             "1=[ref_s].  ~590 MB of activation per stream at W=8/720p; "
                             "drop to 2 first if Gate 1 is near the card limit.")
    parser.add_argument("--lr-resid", type=float, default=0.0,
                        help="ResAdapter lr (0 -> --lr; PLAN_r04 §5 says 1e-3)")
    parser.add_argument("--val-every", type=int, default=0, help="validation cadence in steps")
    parser.add_argument("--val-clips", type=int, default=0, help="how many held-out clips per val")
    parser.add_argument("--val-k-tx", type=int, default=8,
                        help="k_tx used for the val loss split (logits do not depend on it)")
    parser.add_argument("--val-decode-clips", type=int, default=0,
                        help="how many val clips to push through the VAE decoder (0 = latent only)")
    parser.add_argument("--milestones", default=None,
                        help="comma list; default = steps/4, steps/2, steps (§7.8)")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="load everything, encode one clip, exit before the first forward")
    parser.add_argument("--pn", default="0.25M")
    parser.add_argument("--frames", type=int, default=None, help="clip length (default: all)")
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--k-tx", default="0,2,4")
    parser.add_argument("--geometry", default="ben", choices=["a2", "ben"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--w", type=int, default=None)
    parser.add_argument("--model-args", default="{}", help="JSON blob")
    parser.add_argument("--model-args-file", default=None, help="JSON file (preferred)")
    parser.add_argument("--t5", default=None)
    # Gate 0 (AGENTS §7.1): random small trunk, never the 2B model
    parser.add_argument("--random", action="store_true", help="random small trunk (Gate 0)")
    parser.add_argument("--model-type", default="infinity_layer12_po2")
    parser.add_argument("--save", default=None)
    parser.add_argument("--resume", default=None,
                        help="same-run resume; requires an exact parameter match")
    parser.add_argument("--warm-start", default=None,
                        help="start from an earlier milestone (r03 best): the r04 "
                             "modules are allowed to be absent, nothing else")
    parser.add_argument("--ddp", action="store_true", help="launched by torchrun")
    parser.add_argument("--no-freeze-trunk", action="store_true",
                        help="Gate-0 end-to-end gradient check: also train the trunk")
    parser.add_argument("--fixed-start", type=int, default=None,
                        help="pin the window start (single-batch overfit)")
    parser.add_argument("--per-frame", action="store_true",
                        help="run the window frame by frame (memory; 720p)")
    parser.add_argument("--checkpoint-blocks", action="store_true",
                        help="gradient checkpointing per block (needed for 720p)")
    parser.add_argument("--checkpoint-frames", action="store_true",
                        help="checkpoint a whole frame instead of each block: 23 GB -> 0.7 GB")
    parser.add_argument("--train-head", action="store_true",
                        help="Gate 0: unfreeze only the head (stable overfit)")
    args = parser.parse_args(argv)

    rank, world, local = _init_ddp(args.ddp)
    is_main = rank == 0

    register_169()
    schedule = scales_for(args.pn, H_DIV_W_169)
    height, width = (args.h, args.w) if args.h and args.w else (
        schedule[-1][1] * 16,
        schedule[-1][2] * 16,
    )

    model_args = json.loads(open(args.model_args_file).read()) if args.model_args_file else json.loads(args.model_args)
    from .tokenizer import load_tokenizer

    # T=17 at 720p: the 3D VAE's group_norm allocates one 7.47 GiB fp32 buffer and
    # the final upsample another ~4 GiB.  eval.py has always patched these; the
    # *training* path did not, so the only thing keeping r03 alive was having the
    # card to itself -- a co-tenant (any other process on GPU 0) OOMs us at the
    # first encode.  Chunking is exact to 3e-6 (docs/CLUSTER.md measure) and drops
    # the training peak by ~7 GiB.
    from . import vae_mem

    _gn = vae_mem.patch()
    _up = vae_mem.patch_upsample()
    _inplace = vae_mem.patch_conv_inplace()
    if is_main and (_gn or _up or _inplace):
        print(
            f"[train] chunked VAE ops: group_norm={_gn} upsample={_up} "
            f"conv_inplace={bool(_inplace)}"
        )

    tokenizer = load_tokenizer(
        model_args["vae_path"],
        vae_type=model_args.get("vae_type", 32),
        ckpt=args.tokenizer_ckpt,
        chunk=args.temporal_chunk,
        device="cuda",
        require_sha256=args.tokenizer_sha256,
        amp=args.tokenizer_amp,
    )
    vae = tokenizer.vae
    if is_main:
        print("[train] tokenizer: " + json.dumps(tokenizer.describe(), sort_keys=True))
    if args.random:
        model = build_random_infinity(
            vae, model_type=args.model_type, pn=args.pn, batch_size=1
        )
    else:
        model = load_infinity_checkpoint(
            vae,
            model_args["model_path"],
            model_type=model_args.get("model_type", "infinity_2b"),
            pn=model_args.get("pn", args.pn),
            bf16=bool(model_args.get("bf16", 1)),
        )

    from .grid import Grid, Scale

    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(schedule)),
        frames=args.frames or len(os.listdir(args.frames_dir)),
    )
    from .ip import IPPlan

    plan = IPPlan(
        frames=grid.frames, num_scales=grid.num_scales, k_tx=int(args.k_tx.split(",")[0])
    )
    if args.no_freeze_trunk:
        model.requires_grad_(True)
    if args.train_head:
        for module_name in ("head", "head_nm"):
            sub = getattr(model, module_name, None)
            if sub is not None:
                sub.requires_grad_(True)
    module = TemporalInfinity(
        model,
        grid=grid,
        plan=plan,
        geometry=args.geometry,
        checkpoint_blocks=args.checkpoint_blocks,
        checkpoint_frames=args.checkpoint_frames,
        per_frame=args.per_frame,
        adapter_every=args.adapter_every,
        adapter_layers=parse_layers(args.adapter_layers),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        input_adapter=args.input_adapter,
        p_head=args.p_head,
        residual_input=args.residual_input,
        residual_bits=args.residual_bits,
        per_token_gate=args.per_token_gate,
        ref_jitter=args.ref_jitter,
        resid_streams=args.resid_streams,
    ).to("cuda")
    # one decisive line: the trunk size tells a 2B from a random 152M at a glance
    # (the first Gate-1 silently ran the small model because of a $RANDOM clash)
    trunk_params = sum(p.numel() for p in model.parameters())
    _actual_type = args.model_type if args.random else model_args.get("model_type", "")
    print(
        f"[train] trunk: {trunk_params:,} params "
        f"random={bool(args.random)} model_type={_actual_type}"
    )
    print(f"[train] new params: {sum(p.numel() for p in module.parameters() if p.requires_grad):,}")
    _report = {}
    for _name in NEW_PARAM_OWNERS:
        _sub = getattr(module, _name, None)
        if _sub is None:
            continue
        _params = [_sub] if isinstance(_sub, torch.nn.Parameter) else list(_sub.parameters())
        _report[_name] = sum(p.numel() for p in _params)
    if is_main:
        print("[train] new params by owner: " + json.dumps(_report, sort_keys=True))
    start_step = 0
    if args.warm_start:
        report = load_warm_start(module, args.warm_start)
        print(f"[train] warm start {args.warm_start} {report}")
    if args.resume:
        report = load_new_parameters(module, args.resume)
        print(f"[train] resumed {args.resume} {report}")
        start_step = int(report.get("step") or 0)
    if args.start_step is not None:
        start_step = int(args.start_step)
    info = module.self_check()
    if is_main:
        print(json.dumps(info, indent=2, default=str))

    sched = scale_schedule(grid)

    def encode_images(images):
        # 2D: per-frame (same math as r01/r02); 3D: the tokenizer sees the clip.
        # The VAE is parked on CPU while the AR is on the card (see offload()).
        tokenizer.ensure()
        codes = tokenizer.encode(images, sched)
        tokenizer.offload()
        return codes

    if args.split_file:
        from .data import ClipSampler, decode_clip, frames_to_float, freeze_split, list_clips, load_split

        if os.path.exists(args.split_file):
            split = load_split(args.split_file)
        else:
            root = args.dataset_root or os.path.dirname(args.split_file)
            split = freeze_split(list_clips(root), args.split_file, seed=0)
        split.setdefault("clip_frames", args.clip_frames)
        sampler = ClipSampler(
            split, "train", frames=grid.frames, seed=rank * 1000 + 7,
            replace=not args.no_replace,
        )
        if start_step:
            # one clip per rank per optimizer step: replay the stream state
            sampler.skip(start_step)

        # main-scoped RNG for the static-window draw (run() owns its own one)
        _sw_gen = torch.Generator().manual_seed(int(rank) * 7919 + 13)

        def codes(step_idx=None, _sampler=sampler, _gen=_sw_gen):
            clip, start = _sampler.sample()
            frames = decode_clip(
                clip, grid.frames, start, ffmpeg=args.ffmpeg, height=height, width=width
            )
            static = 0
            if args.static_win > 0 and float(torch.rand(1, generator=_gen)) < args.static_win:
                frames = static_window(frames, _gen)
                static = 1
            out = encode_images(frames_to_float(frames, "cuda"))
            codes.static_win = static      # read by run() for the metrics
            return out
        codes.static_win = 0

        print(f"[train] dataset: {len(split['train'])} train clips, "
              f"{len(split['val'])} val clips, {grid.frames}f window")
    else:
        if not args.frames_dir:
            raise SystemExit("pass --split-file or --frames-dir")
        images = _load_images(args.frames_dir, height, width, "cuda")[:, : grid.frames]
        fixed_codes = encode_images(images)

        def codes(step_idx=None, _codes=fixed_codes):
            return _codes

    label = null_label(model, 1)
    text = lambda: prepare_text(model, label)  # noqa: E731 - per step, see run()

    if args.verify_i_frame:
        probe_codes = codes() if callable(codes) else codes
        report_i = verify_i_frame_ignores_p_only(module, probe_codes, text())
        if is_main:
            print("[train] I-frame purity: " + json.dumps(report_i, sort_keys=True))
    if args.dry_run:
        from .layout import VideoLayout

        probe_cfg = TrainConfig(
            steps=1, window=args.window, lr=args.lr,
            k_tx_choices=tuple(int(x) for x in args.k_tx.split(",")),
            geometry=args.geometry, seed=0,
        )
        window = sample_window(plan, probe_cfg, torch.Generator().manual_seed(0))
        window_codes = codes()
        layout = VideoLayout.build(grid, plan, window)
        inputs = module.cell_inputs(
            window_codes, layout, 1, window_codes.q_by_cell[(0, window[0])].dtype, "cuda"
        )
        print(f"[dry-run] window={window} cells={len(inputs)} tokens={layout.num_tokens}")
        print(f"[dry-run] codes={window_codes.describe()}")
        sample = inputs[(1, window[0])]
        print(f"[dry-run] same={tuple(sample.same.shape)} short="
              f"{None if sample.short is None else tuple(sample.short.shape)} "
              f"extra={tuple(sample.extra.shape)}")
        print(f"[dry-run] gpu peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        return 0

    k_tx_stages = parse_k_tx_stages(args.k_tx_stages)
    for _until, _choices in k_tx_stages:
        if max(_choices) > grid.num_scales:
            raise SystemExit(
                f"k_tx curriculum {_choices} exceeds num_scales={grid.num_scales} "
                f"(pn={args.pn}); the tx set would reference cells outside the grid"
            )
    if k_tx_stages and is_main:
        print(f"[train] k_tx curriculum: {k_tx_stages}")

    tokenizer_info = tokenizer.describe()
    cfg = TrainConfig(
        steps=args.steps,
        window=args.window,
        lr=args.lr,
        k_tx_choices=tuple(int(x) for x in args.k_tx.split(",")),
        geometry=args.geometry,
        seed=rank,  # different window per rank, still reproducible
        freeze_trunk=not args.no_freeze_trunk,
        fixed_start=args.fixed_start,
        val_every=args.val_every,
        tx_weight=args.tx_weight,
        suffix_weight=args.suffix_weight,
        lambda_rec=args.lambda_rec,
        lambda_temporal=args.lambda_temporal,
        lambda_ramp=args.lambda_ramp,
        lr_input=args.lr_input,
        lr_lora=args.lr_lora,
        offload_saved=args.offload_saved,
        empty_cache=args.empty_cache,
        warmup=args.warmup,
        cosine=not args.no_cosine,
        k_tx_stages=k_tx_stages,
        residual_input=args.residual_input,
        residual_bits=args.residual_bits,
        static_win=args.static_win,
        per_token_gate=args.per_token_gate,
        ref_jitter=args.ref_jitter,
        lr_resid=args.lr_resid,
    )

    if args.residual_bits and args.p_bias_init_clips > 0:
        # DDP: every rank must end up with the SAME bias.  Sample on rank 0 only
        # and broadcast -- otherwise the ranks diverge in a *trainable* parameter
        # that DDP never re-syncs (it all-reduces gradients, not parameters).
        flip_rates = {}
        if is_main:
            # the marginal must be measured on *real* clips: a static window would
            # push every flip rate towards 0 and quietly kill the static table
            _sw, args.static_win = args.static_win, 0.0
            try:
                flip_rates = init_p_bias(
                    module, codes, clips=args.p_bias_init_clips, grid=grid, plan=plan
                )
            finally:
                args.static_win = _sw
            print("[train] p_bias from train flip rates: "
                  + json.dumps({k: round(v, 4) for k, v in flip_rates.items()}))
        if args.ddp:
            import torch.distributed as tdist

            for row in core_module(module).p_bias:
                tdist.broadcast(row.data, src=0)

    val_fn = None
    if args.val_clips and args.split_file:
        from .data import ClipSampler as _Sampler
        from .data import decode_clip as _decode
        from .data import frames_to_float as _to_float

        # Fixed val clips, fixed window: comparable across milestones (PLAN §3).
        _val_sampler = _Sampler(split, "val", frames=grid.frames, seed=0)
        _val_clips = list(_val_sampler.clips)[: args.val_clips]
        _core = module if not hasattr(module, "module") else module.module
        # window_at(0, W) = P frames (1..W); the I frame comes in as the prefix
        # cache.  Without the prefix the adapter has no reference for (0, 1).
        _val_window = plan.window_at(0, min(args.window, plan.p_per_gop))
        _val_prefix = (0,)
        _val_k_tx = int(args.val_k_tx)
        _decode_clips = max(0, int(args.val_decode_clips))
        _metrics = None
        if _decode_clips:
            from .eval_metrics import Lpips, psnr_per_frame
            from .rec_loss import code_sums as _code_sums
            from .rec_loss import codes_from_logits as _gen_codes
            from .rec_loss import suffix_cells as _suffix
            _metrics = Lpips(device="cuda")

        def val_fn(
            _clips=_val_clips,
            _window=_val_window,
            _prefix=_val_prefix,
            _core=_core,
            _k_tx=_val_k_tx,
            _decode_clips=_decode_clips,
        ):
            accs, losses, suffix_accs = [], [], []
            decode_psnr, decode_lpips = [], []
            with torch.no_grad():
                for index, clip in enumerate(_clips):
                    frames_u8 = _decode(
                        clip, grid.frames, 0, ffmpeg=args.ffmpeg,
                        height=height, width=width,
                    )
                    pixels = _to_float(frames_u8, "cuda")
                    codes_v = encode_images(pixels)
                    logits_v, _, layout_v = _core.forward_window(
                        codes_v, text(), frames=_window, prefix=_val_prefix,
                        per_frame=True,
                    )
                    bits_v = gather_targets(codes_v.bits_by_cell, cells_of(layout_v))
                    metrics_v = step_metrics(
                        logits=logits_v,
                        bits=bits_v,
                        layout=layout_v,
                        plan=plan,
                        k_tx=_k_tx,
                        height=height,
                        width=width,
                    )
                    accs.append(metrics_v["bit_acc"])
                    losses.append(metrics_v["loss"])
                    suffix_accs.append(metrics_v.get("bit_acc_suffix", float("nan")))
                    if index >= _decode_clips or _metrics is None:
                        continue
                    # pixel sanity check: latent losses must not be gamed
                    generated = _gen_codes(
                        vae.quantizer, logits_v, layout_v,
                        _suffix(grid, plan, _k_tx, layout_v.frames),
                    )
                    sums = _code_sums(
                        codes_v.q_by_cell, grid, layout_v.frames, generated
                    )
                    recon = torch.stack([sums[t][0] for t in layout_v.frames], dim=2)
                    recon = recon.to(next(vae.parameters()).dtype)
                    tokenizer.ensure()
                    decoded = tokenizer.decode(recon)
                    tokenizer.offload()
                    # frames_to_float is (B,T,3,H,W); metrics want (B,3,T,H,W)
                    gt = pixels.permute(0, 2, 1, 3, 4)[:, :, list(layout_v.frames)]
                    decode_psnr.append(float(psnr_per_frame(decoded, gt).mean()))
                    decode_lpips.append(float(_metrics(decoded, gt).mean()))

            out = {
                "val_acc": sum(accs) / len(accs),
                "val_loss": sum(losses) / len(losses),
                "val_clips": len(_clips),
                "val_k_tx": float(_k_tx),
            }
            finite = [v for v in suffix_accs if v == v]
            if finite:
                out["val_acc_suffix"] = sum(finite) / len(finite)
            if decode_psnr:
                # pixel sanity check: latent losses must not be gamed
                out["val_decode_psnr"] = sum(decode_psnr) / len(decode_psnr)
                out["val_decode_lpips"] = sum(decode_lpips) / len(decode_lpips)
            return out

    if args.milestones:
        milestones = tuple(int(x) for x in args.milestones.split(",") if x.strip())
    else:
        steps = args.steps
        milestones = tuple(sorted({max(1, steps // 4), max(1, steps // 2), steps}))
    if is_main:
        print(f"[train] milestone checkpoints at {milestones}")

    optimizer = None
    forward_call = None
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        module = DDP(module, device_ids=[local], find_unused_parameters=True)
        forward_call = lambda codes, text, window, prefix: module(  # noqa: E731
            codes, text, frames=window, prefix=prefix, per_frame=args.per_frame
        )

    history = run(
        module,
        codes,
        text,
        plan,
        grid,
        cfg,
        args.out,
        height=height,
        width=width,
        optimizer=optimizer,
        is_main=is_main,
        forward_call=forward_call,
        save_path=args.save,
        save_every=args.save_every,
        milestones=milestones,
        save_dir=args.out,
        max_minutes=args.max_minutes,
        val_fn=val_fn,
        quantizer=vae.quantizer,
        start_step=start_step,
        meta=tokenizer_info,
        log_fn=(lambda metrics: print(json.dumps(metrics, ensure_ascii=False)))
        if is_main
        else None,
    )
    if is_main:
        print(f"[train] {len(history)} steps, metrics at {args.out}/metrics.jsonl")
    if world > 1:
        import torch.distributed as tdist

        tdist.destroy_process_group()
    return 0
if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
