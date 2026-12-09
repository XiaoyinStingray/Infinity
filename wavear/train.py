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
    tx_weight: float = 1.0  # loss weight of *transmitted* cells (suffix = 1.0)
    warmup: int = 0
    cosine: bool = True
    k_tx_stages: tuple[tuple[float, tuple[int, ...]], ...] = ()  # (until_fraction, choices)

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
NEW_PARAM_OWNERS = ("dense", "roles", "adapters", "e_time", "e_type", "e_start")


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
        params, lr=cfg.lr, weight_decay=cfg.weight_decay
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
    kv_tokens = count_kv_tokens(grid, plan, cfg.geometry)
    history: list[dict] = []
    wall_started = time.time()

    for step in range(cfg.steps):
        started = time.time()
        # The text front-end is cheap; rebuilding it each step keeps the graph
        # per-step.  Reusing one TextCtx would fail on the second backward as
        # soon as the text projections are trainable (Gate-0 unfreeze).
        step_text = text() if callable(text) else text
        data_started = time.time()
        step_codes = codes() if callable(codes) else codes
        data_s = time.time() - data_started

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

        prefix = tuple(range(0, window[0])) if window[0] > 0 else ()
        fwd_started = time.time()
        if forward_call is not None:
            logits, layout = forward_call(step_codes, step_text, window=window, prefix=prefix)
        else:
            logits, _hidden, layout = module.forward_window(
                step_codes, step_text, frames=window, prefix=prefix
            )
        fwd_s = time.time() - fwd_started
        bits = gather_targets(step_codes.bits_by_cell, cells_of(layout))
        if checks and step == 0:
            assert_first_batch(logits, bits, layout)

        if cfg.tx_weight != 1.0:
            # R-D: a transmitted cell's bits come from the stream, so its CE is
            # only a regulariser; the suffix (k >= k_tx) is what the decoder
            # must predict, so it carries full weight.
            weights = torch.ones(logits.shape[:2], device=logits.device)
            for cell in cells_of(layout):
                if cell[0] < k_tx and not plan.is_i(cell[1]):
                    sl = layout.token_slice(cell)
                    weights[:, sl] = cfg.tx_weight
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

        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        optimizer.step()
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
            extra={
                "grad_norm": float(grad_norm),
                "step_time_s": time.time() - started,
                "data_s": data_s,
                "i_frame_s": i_frame_s,
                "fwd_s": fwd_s,
                "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30
                if torch.cuda.is_available()
                else 0.0,
            },
        )
        metrics.update(gate_stats(module))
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
            save_new_parameters(core_module(module), path, extra=asdict(cfg))
            print(f"[train] milestone checkpoint step {step + 1} -> {path}")

    if is_main and save_path:
        from .infinity_trunk import save_new_parameters

        save_new_parameters(core_module(module), save_path, extra=asdict(cfg))
        print(f"[train] saved new parameters to {save_path}")
    return history


# ----------------------------------------------------------------------
# cluster entry (needs VAE + weights + frames; not covered by unit tests)
# ----------------------------------------------------------------------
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
        load_vae,
        null_label,
        prepare_text,
    )
    from .resolution import H_DIV_W_169, register_169, scales_for
    from .token import encode_clip, scale_schedule

    parser = argparse.ArgumentParser(description="v2 temporal AR probe")
    parser.add_argument("--frames-dir", default=None, help="folder of im000.png ...")
    parser.add_argument("--split-file", default=None, help="frozen progvc720 train/val json")
    parser.add_argument("--dataset-root", default=None, help="progvc720 root (freeze split)")
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    parser.add_argument("--clip-frames", type=int, default=81, help="frames per source clip")
    parser.add_argument("--save-every", type=int, default=0, help="debug: periodic ckpt")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--no-cosine", action="store_true")
    parser.add_argument("--tx-weight", type=float, default=1.0,
                        help="loss weight of transmitted cells (suffix is always 1.0)")
    parser.add_argument("--k-tx-stages", default=None,
                        help="curriculum, e.g. '0.3:12,10,8 0.7:8,6 1.0:6,4'")
    parser.add_argument("--val-every", type=int, default=0, help="validation cadence in steps")
    parser.add_argument("--val-clips", type=int, default=0, help="how many held-out clips per val")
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
    parser.add_argument("--resume", default=None)
    parser.add_argument("--ddp", action="store_true", help="launched by torchrun")
    parser.add_argument("--no-freeze-trunk", action="store_true",
                        help="Gate-0 end-to-end gradient check: also train the trunk")
    parser.add_argument("--fixed-start", type=int, default=None,
                        help="pin the window start (single-batch overfit)")
    parser.add_argument("--per-frame", action="store_true",
                        help="run the window frame by frame (memory; 720p)")
    parser.add_argument("--checkpoint-blocks", action="store_true",
                        help="gradient checkpointing per block (needed for 720p)")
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
    vae = load_vae(
        model_args["vae_path"],
        model_args.get("vae_type", 32),
        model_args.get("apply_spatial_patchify", 0),
    )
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
        per_frame=args.per_frame,
    ).to("cuda")
    print(f"[train] new params: {sum(p.numel() for p in module.parameters() if p.requires_grad):,}")
    if args.resume:
        report = load_new_parameters(module, args.resume)
        print(f"[train] resumed {args.resume} {report}")
    info = module.self_check()
    if is_main:
        print(json.dumps(info, indent=2, default=str))

    sched = scale_schedule(grid)

    def encode_images(images):
        with torch.no_grad():
            raws = []
            for t in range(images.shape[1]):
                raw = vae.encode_for_raw_features(images[:, t], scale_schedule=sched)[0]
                raws.append(raw.squeeze(2) if raw.dim() == 5 else raw)
            return encode_clip(vae.quantizer, torch.stack(raws, dim=1), sched)

    if args.split_file:
        from .data import ClipSampler, decode_clip, frames_to_float, freeze_split, list_clips, load_split

        if os.path.exists(args.split_file):
            split = load_split(args.split_file)
        else:
            root = args.dataset_root or os.path.dirname(args.split_file)
            split = freeze_split(list_clips(root), args.split_file, seed=0)
        split.setdefault("clip_frames", args.clip_frames)
        sampler = ClipSampler(split, "train", frames=grid.frames, seed=rank * 1000 + 7)

        def codes(step_idx=None, _sampler=sampler):
            clip, start = _sampler.sample()
            frames = decode_clip(
                clip, grid.frames, start, ffmpeg=args.ffmpeg, height=height, width=width
            )
            return encode_images(frames_to_float(frames, "cuda"))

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
        warmup=args.warmup,
        cosine=not args.no_cosine,
        k_tx_stages=k_tx_stages,
    )

    val_fn = None
    if args.val_clips and args.split_file:
        from .data import ClipSampler as _Sampler
        from .data import decode_clip as _decode
        from .data import frames_to_float as _to_float

        _val_sampler = _Sampler(split, "val", frames=grid.frames, seed=0)
        _val_clips = list(_val_sampler.clips)[: args.val_clips]
        _core = module if not hasattr(module, "module") else module.module
        _val_window = plan.window_at(0, min(args.window, plan.p_per_gop))

        def val_fn(_clips=_val_clips, _window=_val_window, _core=_core):
            accs, losses = [], []
            with torch.no_grad():
                for clip in _clips:
                    frames_u8 = _decode(
                        clip, grid.frames, 0, ffmpeg=args.ffmpeg,
                        height=height, width=width,
                    )
                    codes_v = encode_images(_to_float(frames_u8, "cuda"))
                    logits_v, _, layout_v = _core.forward_window(
                        codes_v, text(), frames=_window, per_frame=True
                    )
                    bits_v = gather_targets(codes_v.bits_by_cell, cells_of(layout_v))
                    bl = bit_cross_entropy(logits_v, bits_v)
                    pred = logits_v.reshape(*logits_v.shape[:2], -1, 2).argmax(dim=-1)
                    accs.append(float((pred == bits_v.long()).float().mean()))
                    losses.append(float(bl.mean()))
            return {
                "val_acc": sum(accs) / len(accs),
                "val_loss": sum(losses) / len(losses),
                "val_clips": len(_clips),
            }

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
