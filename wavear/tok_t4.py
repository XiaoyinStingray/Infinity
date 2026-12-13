"""T4 MRTC tokenizer fine-tune (PLAN_MRTC §2, Eq 4–8 on video).

What is trainable: the 3D-inflated **encoder** (and the per-frame quantizer,
which is parameter-free).  The 3D causal **decoder** and the temporal **AR v0**
keep their parameters frozen, but their *activations* stay in the graph — the
rate gradient has to travel through the frozen AR back to the prefix codes, and
the distortion gradient through the frozen decoder.

One step = one P frame (PLAN_MRTC §2.3, nine steps):

```text
target t, k_tx ~ U{1..K}
win = t-ctx .. t                       # ctx=3, so 4 frames
E(win) -> q/bits ; past + extra refs detached
AR cache(win[:-1]) ; AR TF forward(target) with grad
suffix = argmax(logits) detached ; decode(win) -> L_dist(target) + λ_k R_tok(prefix)
backward -> E only
```

Deviations from a literal reading of the plan, all recorded here on purpose:

* **the window is the AR's context**: a cache frame's ``short`` reference is the
  *hidden* of ``t-1`` (not its ``q``), so caching ``win[:-1]`` alone leaves the
  first cached frame's reference dangling.  Two exact-inside-the-window cases
  (:func:`ar_plan_for`): while the window still contains the GOP's I frame
  (``offset <= ctx``) cache ``0 .. target-1``; later in the GOP cache
  ``offset .. target-1`` and make ``offset`` this window's I anchor.  The rate
  model then sees ``dt_i`` up to ``ctx`` deep instead of the whole past it sees
  at eval — PLAN_MRTC §2.3's conservative window approximation.  Caching the
  full prefix instead costs ~1.4 GiB per frame (32 layers x 44.8 MiB) and does
  not fit next to the 3D VAE on one 80 GiB GPU.
* the training window is a window: past frames are decoded from their GT codes
  (plan §2.3 Step 7), so G3 measures how optimistic that is against the
  bits-only rollout used at eval.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .data import ClipSampler, decode_clip, frames_to_float, load_split
from .grid import Grid
from .infinity_trunk import (
    TemporalInfinity,
    build_random_infinity,
    load_infinity_checkpoint,
    load_new_parameters,
    null_label,
    prepare_text,
)
from .ip import IPPlan
from .mrtc import (
    MrtcObjective,
    MrtcWeights,
    PrefixPlan,
    gop_plan,
    temporal_infinity_frame,
)
from .tok_metrics import Perceptual, mean_metrics, recon_metrics, try_dists
from .tok_vae import (
    assert_identity_quantizer,
    assert_quantizer_contract,
    assert_schedule_169,
    decode,
    encode_clip,
    encode_clip_gop,
    grid_169,
    schedule_169,
    sum_codes_from_cells,
    to_bcthw,
)
from .token import ClipCodes, bits_to_codes


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------
@dataclass
class T4Config:
    steps: int = 10000
    ctx: int = 3
    lr: float = 1e-5
    lr_min: float = 1e-6
    warmup: int = 200
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    amp: str = "bf16"
    l1: float = 1.0
    perc: float = 0.1
    temporal_l1: float = 0.25
    temporal_perc: float = 0.05
    temporal_latent: float = 0.0
    c: float = 1.0
    lambda_star: float = 0.0
    i_period: int | None = None
    temporal_pairs: str = "target"
    log_every: int = 10
    val_every: int = 500
    val_clips: int = 8
    val_k_tx: int | None = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.ctx < 1:
            raise ValueError(
                "ctx must be >= 1: L_temporal needs a previous frame and the AR "
                "needs t-1 as its short reference"
            )
        if self.amp not in ("bf16", "fp32"):
            raise ValueError(f"amp must be bf16/fp32, got {self.amp!r}")
        if self.lambda_star < 0:
            raise ValueError("lambda_star must be >= 0")
        if self.temporal_pairs not in ("all", "target"):
            raise ValueError(
                f"temporal_pairs must be 'all' or 'target', got {self.temporal_pairs!r}"
            )

    @property
    def amp_dtype(self) -> torch.dtype | None:
        return torch.bfloat16 if self.amp == "bf16" else None

    @property
    def window(self) -> int:
        """Frames in the coded window: ``ctx`` past frames + the target."""
        return self.ctx + 1

    def weights(self) -> MrtcWeights:
        return MrtcWeights(
            l1=self.l1,
            perc=self.perc,
            latent=0.0,
            temporal_l1=self.temporal_l1,
            temporal_perc=self.temporal_perc,
            temporal_latent=self.temporal_latent,
        )

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * (step + 1) / max(self.warmup, 1)
        span = max(self.steps - self.warmup, 1)
        progress = min(max((step - self.warmup) / span, 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1 + math.cos(math.pi * progress))

    def milestones(self) -> tuple[int, ...]:
        """AGENTS §7.8: 1/4, 2/4, 4/4 only."""
        return tuple(
            sorted({max(1, self.steps // 4), max(1, self.steps // 2), self.steps})
        )


# ----------------------------------------------------------------------
# cell bookkeeping
# ----------------------------------------------------------------------
def shift_codes(codes: ClipCodes, offset: int) -> ClipCodes:
    """Re-key local frames ``0..n-1`` to global frames ``offset..offset+n-1``."""
    if offset == 0:
        return codes
    return ClipCodes(
        q_by_cell={(k, t + offset): q for (k, t), q in codes.q_by_cell.items()},
        bits_by_cell={(k, t + offset): b for (k, t), b in codes.bits_by_cell.items()},
        scale_schedule=codes.scale_schedule,
    )


def merge_codes(*codes: ClipCodes) -> ClipCodes:
    """Union of disjoint frame sets (later entries win on a collision)."""
    if not codes:
        raise ValueError("merge_codes needs at least one ClipCodes")
    q: dict = {}
    bits: dict = {}
    schedule = codes[0].scale_schedule
    for item in codes:
        if item.scale_schedule != schedule:
            raise ValueError("cannot merge codes with different schedules")
        q.update(item.q_by_cell)
        bits.update(item.bits_by_cell)
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=schedule)


def detach_frames(codes: ClipCodes, keep: Iterable[int]) -> ClipCodes:
    """Detach every cell except the frames in ``keep`` (the target)."""
    keep = set(keep)
    return ClipCodes(
        q_by_cell={
            cell: (q if cell[1] in keep else q.detach())
            for cell, q in codes.q_by_cell.items()
        },
        bits_by_cell={
            cell: (b if cell[1] in keep else b.detach())
            for cell, b in codes.bits_by_cell.items()
        },
        scale_schedule=codes.scale_schedule,
    )


def ar_plan_for(
    plan: PrefixPlan, offset: int, target: int, ctx: int, *, fallback_period: int
) -> tuple[IPPlan, int]:
    """AR-side plan + cache start for one window (see the module docstring).

    Two regimes, both exact inside the window:

    * ``offset <= ctx``: the window still contains the GOP's real I frame, so
      cache ``0 .. target-1`` (at most ``ctx + 2`` frames) and keep the true
      plan.  Every reference of a cache frame is then already cached.
    * ``offset > ctx``: cache only ``offset .. target-1`` and make ``offset``
      this window's I anchor (``i_period = offset``).  ``i_period`` must not put
      another I inside the window: ``2*offset > offset + ctx = target`` holds.

    ``IPPlan`` (not ``PrefixPlan``) is what ``TemporalInfinity`` consumes:
    ``short_ref`` / ``long_ref`` / ``time_index`` are derived from ``i_period``.
    """
    if offset > ctx:
        period, cache_start = offset, offset
    else:
        period, cache_start = fallback_period, 0
    return (
        IPPlan(
            frames=plan.frames,
            num_scales=plan.num_scales,
            k_tx=plan.k_tx,
            i_period=period,
        ),
        cache_start,
    )


def assemble_ar_codes(
    vae,
    frames_win: torch.Tensor,
    schedule,
    *,
    offset: int,
    target: int,
    amp_dtype: torch.dtype | None,
) -> tuple[ClipCodes, ClipCodes]:
    """Returns ``(window_codes, ar_codes)``.

    ``window_codes`` keeps the gradient on **all** window frames (the decoder is
    causal, so the target's pixels do depend on the past ones);
    ``ar_codes`` detaches everything but the target frame, which is what the
    frozen rate model is allowed to see as a "past".
    """
    window_codes, _ = encode_clip(
        vae, frames_win, schedule, temporal=True, autocast_dtype=amp_dtype
    )
    window_codes = shift_codes(window_codes, offset)
    return window_codes, detach_frames(window_codes, keep=(target,))


# ----------------------------------------------------------------------
# one training step
# ----------------------------------------------------------------------
def t4_step(
    vae,
    ar,
    text,
    frames_win: torch.Tensor,
    schedule,
    plan: PrefixPlan,
    target: int,
    cfg: T4Config,
    optimizer: torch.optim.Optimizer,
    *,
    perceptual: Perceptual | None = None,
    frame_offset: int | None = None,
    lambda_star: float | None = None,
) -> dict[str, float]:
    """Encode a window, score the frozen AR, decode, and update ``E`` once."""
    weights = cfg.weights()
    weights.check()
    if plan.is_i(target):
        raise ValueError(f"target {target} is an I frame; MRTC trains P frames")
    if frames_win.ndim != 5 or frames_win.shape[0] != 1:
        raise ValueError(f"frames_win must be (1,3,T,H,W), got {tuple(frames_win.shape)}")
    offset = (
        int(frame_offset)
        if frame_offset is not None
        else max(0, target - (frames_win.shape[2] - 1))
    )
    if offset + frames_win.shape[2] - 1 != target:
        raise ValueError(
            f"window {tuple(frames_win.shape)} at offset {offset} does not end on "
            f"target {target}"
        )

    vae.train()
    optimizer.zero_grad(set_to_none=True)

    codes, ar_codes = assemble_ar_codes(
        vae,
        frames_win,
        schedule,
        offset=offset,
        target=target,
        amp_dtype=cfg.amp_dtype,
    )

    ar.plan, cache_start = ar_plan_for(
        plan, offset, target, cfg.ctx, fallback_period=cfg.i_period
    )
    cache_frames = tuple(range(cache_start, target))
    cache = ar.build_prefix_cache(ar_codes, text, cache_frames)
    teacher = temporal_infinity_frame(ar, text, ar_codes, target, cache=cache)

    objective = MrtcObjective(
        vae,
        schedule,
        temporal=True,
        perceptual=perceptual,
        i_period=cfg.i_period,
        ctx=cfg.ctx,
        c=cfg.c,
    )
    terms = objective.step(
        codes=codes,
        target_frame=target,
        ar=teacher,
        gt_frames=frames_win,
        plan=plan,
        lambda_star=cfg.lambda_star if lambda_star is None else float(lambda_star),
        weights=weights,
        frame_offset=offset,
        temporal_pairs=cfg.temporal_pairs,
    )
    terms.total.backward()

    params = [p for p in vae.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
    optimizer.step()

    out = {key: float(value) for key, value in terms.parts.items()}
    out["grad_norm"] = float(
        grad_norm if isinstance(grad_norm, (int, float)) else grad_norm.item()
    )
    out["k_tx"] = float(plan.k_tx)
    out["target"] = float(target)
    out["window"] = float(frames_win.shape[2])
    out["ar_context"] = float(target - offset)
    out["suffix_tokens"] = float(
        sum(int(teacher.logits_by_cell[cell].shape[1]) for cell in plan.suffix_cells(target))
    )
    out["nominal_bits_per_frame"] = float(
        sum(int(codes.bits_by_cell[(k, target)].numel()) for k in range(len(schedule)))
    )
    return out


def gradient_ratio(
    vae,
    ar,
    text,
    frames_win: torch.Tensor,
    schedule,
    plan: PrefixPlan,
    target: int,
    cfg: T4Config,
    *,
    perceptual: Perceptual | None = None,
    frame_offset: int | None = None,
) -> dict[str, float]:
    """Step-0 calibration: ``||∂(λ_k R_tok)/∂θ|| / ||∂L_dist/∂θ||`` at λ*=1.

    PLAN_MRTC §4 asks for three order-of-magnitude candidates around this ratio;
    the probe runs then decide.  Two backwards with ``retain_graph`` (one step).
    """
    import copy

    cfg_zero = copy.copy(cfg)
    cfg_zero.lambda_star = 0.0
    offset = (
        int(frame_offset)
        if frame_offset is not None
        else max(0, target - (frames_win.shape[2] - 1))
    )
    codes, ar_codes = assemble_ar_codes(
        vae,
        frames_win,
        schedule,
        offset=offset,
        target=target,
        amp_dtype=cfg.amp_dtype,
    )
    ar.plan, cache_start = ar_plan_for(
        plan, offset, target, cfg.ctx, fallback_period=cfg.i_period
    )
    cache = ar.build_prefix_cache(ar_codes, text, tuple(range(cache_start, target)))
    teacher = temporal_infinity_frame(ar, text, ar_codes, target, cache=cache)
    objective = MrtcObjective(
        vae,
        schedule,
        temporal=True,
        perceptual=perceptual,
        i_period=cfg.i_period,
        ctx=cfg.ctx,
        c=cfg.c,
    )
    common = dict(
        codes=codes,
        target_frame=target,
        ar=teacher,
        gt_frames=frames_win,
        plan=plan,
        weights=cfg.weights(),
        frame_offset=offset,
        temporal_pairs=cfg.temporal_pairs,
    )
    terms = objective.step(lambda_star=0.0, **common)
    params = [p for p in vae.parameters() if p.requires_grad]
    g_dist = torch.autograd.grad(
        terms.dist, params, retain_graph=True, allow_unused=True
    )
    g_rate = torch.autograd.grad(terms.rate_bits, params, retain_graph=False, allow_unused=True)
    norm = lambda grads: math.sqrt(  # noqa: E731
        sum(float(g.pow(2).sum()) for g in grads if g is not None)
    )
    d, r = norm(g_dist), norm(g_rate)
    return {
        "grad_dist": d,
        "grad_rate": r,
        "ratio": r / d if d > 0 else float("inf"),
        "k_tx": float(plan.k_tx),
        "target": float(target),
    }


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def load_t4_window(
    clip_path: str,
    target: int,
    ctx: int,
    *,
    clip_start: int = 0,
    total_frames: int = 81,
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, int]:
    """Pixels ``target-ctx .. target`` (local to the GOP at ``clip_start``).

    Returns ``(window, offset)``: ``window`` is ``(1,3,n,H,W)`` and ``offset``
    is the local index of its first frame.  No frames outside the window are
    read: the AR context is truncated there (see the module docstring).
    """
    if not 1 <= target < total_frames:
        raise ValueError(f"target {target} outside [1, {total_frames})")
    t_abs = clip_start + target
    start = max(clip_start, t_abs - ctx)
    n = t_abs - start + 1
    raw = decode_clip(clip_path, n, start, seek=start > 0)
    return to_bcthw(frames_to_float(raw, device=device)), start - clip_start


# ----------------------------------------------------------------------
# eval (bits only)
# ----------------------------------------------------------------------
def _header_and_stream(
    codes: ClipCodes,
    plan: PrefixPlan,
    grid: Grid,
    height: int,
    width: int,
    i_period: int,
):
    """Declare the GOP of the **checkpoint** (33), not of the eval clip.

    ``i_period_of(plan)`` scans the clip's own I flags: on an 8-frame eval clip
    where only frame 0 is an I it returns 8, which then disagrees with the
    module's plan (built for the 33-frame ckpt) and ``decode_stream`` refuses.
    """
    from .eval import encode_stream, header_for

    header = header_for(grid, plan, height, width, i_period=i_period)
    return header, encode_stream(codes, plan, header)


@torch.no_grad()
def rollout_clip(
    vae,
    temporal,
    text,
    codes: ClipCodes,
    grid: Grid,
    k_tx: int,
    *,
    i_period: int,
    height: int,
    width: int,
) -> dict:
    """Bits-only decode: prefix from the stream, suffix from AR argmax."""
    from .eval import decode_stream

    plan = gop_plan(grid, k_tx, i_period=i_period)
    temporal.plan = IPPlan(
        frames=grid.frames, num_scales=grid.num_scales, k_tx=k_tx, i_period=i_period
    )
    header, stream = _header_and_stream(
        codes, plan, grid, height, width, i_period
    )
    result = decode_stream(
        stream.to_bytes(),
        model=temporal.model,
        vae=vae,
        text=text,
        grid=grid,
        temporal=temporal,
        temporal_vae=True,
    )
    return {"recon": result.recon, "stats": result.stats, "codes": result}


@torch.no_grad()
def tf_clip(
    vae,
    temporal,
    text,
    codes: ClipCodes,
    grid: Grid,
    k_tx: int,
    *,
    i_period: int,
) -> dict:
    """Training surrogate: one teacher-forced pass per frame, suffix = argmax.

    Past frames still feed the cache, but every frame is scored from its **GT**
    prefix (and its GT coarser suffix cells), which is exactly what
    :func:`t4_step` sees.  G3 reports the LPIPS gap to :func:`rollout_clip`.
    """
    schedule = codes.scale_schedule
    plan = gop_plan(grid, k_tx, i_period=i_period)
    temporal.plan = IPPlan(
        frames=grid.frames, num_scales=grid.num_scales, k_tx=k_tx, i_period=i_period
    )
    q_by_cell: dict = {}
    cache: dict = {}
    for t in range(grid.frames):
        frame_codes = ClipCodes(
            q_by_cell={cell: q for cell, q in codes.q_by_cell.items() if cell[1] == t},
            bits_by_cell={
                cell: b for cell, b in codes.bits_by_cell.items() if cell[1] == t
            },
            scale_schedule=schedule,
        )
        merged = merge_codes(
            ClipCodes(
                q_by_cell=q_by_cell,
                bits_by_cell={},
                scale_schedule=schedule,
            ),
            frame_codes,
        )
        teacher = temporal_infinity_frame(
            temporal, text, detach_frames(merged, keep=()), t, cache=cache
        )
        for k in range(grid.num_scales):
            cell = (k, t)
            if plan.is_i(t) or k < k_tx:
                q_by_cell[cell] = codes.q_by_cell[cell]
            else:
                bits = teacher.logits_by_cell[cell].argmax(dim=-1)
                q_by_cell[cell] = bits_to_codes(
                    vae.quantizer,
                    bits,
                    grid.scale(k).height,
                    grid.scale(k).width,
                )
    summed = sum_codes_from_cells(
        ClipCodes(q_by_cell=q_by_cell, bits_by_cell={}, scale_schedule=schedule)
    )
    return {"recon": decode(vae, summed, temporal=True)}


@torch.no_grad()
def eval_clip_rollout(
    vae,
    temporal,
    text,
    frames_bcthw: torch.Tensor,
    grid: Grid,
    *,
    k_tx: int,
    i_period: int,
    perceptual: Perceptual | None = None,
    dists=None,
) -> dict[str, object]:
    """One clip: encode (frozen encoder context) -> stream -> decode -> metrics."""
    schedule = tuple(
        (1, grid.scale(k).height, grid.scale(k).width) for k in range(grid.num_scales)
    )
    codes, _ = encode_clip_gop(
        vae, frames_bcthw, schedule, temporal=True, i_period=i_period
    )
    height, width = frames_bcthw.shape[-2:]
    out = rollout_clip(
        vae,
        temporal,
        text,
        codes,
        grid,
        k_tx,
        i_period=i_period,
        height=height,
        width=width,
    )
    metrics = recon_metrics(
        frames_bcthw, out["recon"], perceptual=perceptual, dists=dists
    ).as_dict()
    # prefix rate comes from the stream itself: I + P prefix + header + side
    # (AGENTS §7.5); `rate_bpp_ideal` is still not the coded bpp.
    return {**metrics, **out["stats"]}


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
@torch.no_grad()
def validate_rollout(
    vae,
    temporal,
    text,
    split: dict,
    grid: Grid,
    *,
    device,
    eval_frames: int,
    val_clips: int,
    k_tx: int,
    i_period: int,
    perceptual: Perceptual | None = None,
    dists=None,
) -> tuple[dict, list[dict]]:
    rows = []
    for clip_path in split["val"][:val_clips]:
        raw = decode_clip(clip_path, eval_frames)
        frames = to_bcthw(frames_to_float(raw, device=device))
        rows.append(
            eval_clip_rollout(
                vae,
                temporal,
                text,
                frames,
                grid,
                k_tx=k_tx,
                i_period=i_period,
                perceptual=perceptual,
                dists=dists,
            )
        )
    summary = mean_metrics(rows)
    summary["clips"] = len(rows)
    summary["frames"] = eval_frames
    summary["k_tx"] = k_tx
    return summary, rows


# ----------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------
def load_t4_tokenizer(vae_path: str, ckpt: str, *, device: str, chunk: int):
    """T3-20k package -> 3D VAE with a trainable encoder, frozen decoder."""
    from .tokenizer import load_tokenizer

    tok = load_tokenizer(
        vae_path, ckpt=ckpt, chunk=chunk, device=device, amp="bf16"
    )
    vae = tok.vae
    vae.requires_grad_(False)
    vae.encoder.requires_grad_(True)
    vae.train()
    vae.decoder.eval()
    return tok, vae


def build_temporal(
    vae,
    model_args_path: str,
    ar_ckpt: str | None,
    *,
    random_init: bool = False,
    base_only: bool = False,
    model_type: str | None = None,
    pn: str | None = None,
    use_flex_attn: bool | None = None,
    grid: Grid,
    i_period: int,
    geometry: str = "ben",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    per_frame: bool = True,
    checkpoint_blocks: bool = True,
    adapter_every: int = 1,
    input_adapter: bool = True,
    p_head: bool = True,
    encoder_trainable: bool = False,
) -> TemporalInfinity:
    """Frozen AR v0 on the T3 tokenizer (r03 recipe, PLAN_r03 §2)."""
    # the RoPE cache / flex masks are built in Infinity.__init__ from the
    # registered 16:9 ladder; without this the first forward raises KeyError
    from .resolution import register_169

    register_169()
    model_args = json.loads(Path(model_args_path).read_text(encoding="utf-8"))
    device = next(vae.parameters()).device
    on_cuda = torch.device(device).type == "cuda"
    if random_init:
        # Gate-0 only (AGENTS 7.1): same module tree, random small trunk
        model = build_random_infinity(
            vae,
            model_type=model_type or "infinity_layer12_po2",
            pn=pn or model_args.get("pn", "1M"),
            device=str(device),
            bf16=on_cuda,
            use_flex_attn=True if use_flex_attn is None else bool(use_flex_attn),
        )
    else:
        if not ar_ckpt and not base_only:
            raise ValueError("build_temporal needs an AR checkpoint (or random_init)")
        model = load_infinity_checkpoint(
            vae,
            model_args["model_path"],
            model_type=model_type or model_args.get("model_type", "infinity_2b"),
            pn=pn or model_args.get("pn", "1M"),
            bf16=bool(model_args.get("bf16", 1)),
        )
    temporal = TemporalInfinity(
        model,
        grid=grid,
        plan=IPPlan(
            frames=grid.frames, num_scales=grid.num_scales, k_tx=1, i_period=i_period
        ),
        geometry=geometry,
        adapter_every=adapter_every,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        input_adapter=input_adapter,
        p_head=p_head,
        per_frame=per_frame,
        checkpoint_blocks=checkpoint_blocks,
    )
    # the wrapper owns new modules (adapters / e_time / dense); they are built on
    # CPU, so it must follow the trunk to the device before any forward
    temporal = temporal.to(device)
    if base_only:
        # memory probe only: real 2B trunk, r03 adapters stay at their init
        report = {"base_only": True}
    elif random_init or not ar_ckpt:
        report = {"random_init": True}
    else:
        report = load_new_parameters(temporal, ar_ckpt)
    # ``Infinity(vae_local=vae)`` keeps the tokenizer as a submodule, so freezing
    # the AR also freezes the shared VAE: re-open exactly the encoder (T4 trains
    # E + Q; the decoder stays frozen).
    temporal.requires_grad_(False)
    vae.requires_grad_(False)
    if encoder_trainable:
        vae.encoder.requires_grad_(True)
    vae.decoder.requires_grad_(False)
    temporal.eval()
    temporal.ar_report = report  # type: ignore[attr-defined]
    return temporal


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T4 MRTC tokenizer fine-tune (PLAN_MRTC)"
    )
    parser.add_argument("--vae", required=True, help="infinity_vae_d32reg.pth")
    parser.add_argument("--tokenizer-ckpt", required=True,
                        help="T3-20k package: the T4 init pin")
    parser.add_argument("--model-args", required=True, help="wavear/pbs/model_args_2b.json")
    parser.add_argument("--ar-ckpt", default=None, help="AR v0 (r03) milestone checkpoint")
    parser.add_argument("--ar-random", action="store_true",
                        help="Gate-0: random trunk of the same module tree, no AR ckpt")
    parser.add_argument("--ar-base-only", action="store_true",
                        help="memory probe: real 2B trunk, r03 adapters uninitialised")
    parser.add_argument("--model-type", default=None, help="override model_args model_type")
    parser.add_argument("--pn", default=None, help="override pn (Gate-0 small model)")
    parser.add_argument("--split", required=True, help="frozen progvc720_split.json")
    parser.add_argument("--out", required=True, help="exp/<group>/<campaign>/<run>")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--ctx", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--temporal-chunk", type=int, default=2)
    parser.add_argument("--l1", type=float, default=1.0)
    parser.add_argument("--perc", type=float, default=0.1)
    parser.add_argument("--temporal-l1", type=float, default=0.25)
    parser.add_argument("--temporal-perc", type=float, default=0.05)
    parser.add_argument("--temporal-latent", type=float, default=0.0)
    parser.add_argument("--temporal-pairs", choices=("all", "target"), default="target")
    parser.add_argument("--c", type=float, default=1.0, help="Eq 7 constant")
    parser.add_argument("--lambda-star", type=float, default=0.0,
                        help="Eq 7 λ*; 0 = rate term off (step-0 / G0 runs)")
    parser.add_argument("--lambda-probe", action="store_true",
                        help="500-step λ probe: no checkpoints, val at the end")
    parser.add_argument("--grad-ratio", action="store_true",
                        help="one step, print ||g_rate||/||g_dist|| at λ*=1, then exit")
    parser.add_argument("--i-period", type=int, default=33,
                        help="GOP declared by the AR ckpt (33); eval clips may be shorter")
    parser.add_argument("--eval-frames", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=500, help="0 = final only")
    parser.add_argument("--val-clips", type=int, default=8)
    parser.add_argument("--val-k-tx", type=int, default=8)
    parser.add_argument("--test-list", default=None, help="UVG / HEVC-B list or dir")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="1 step, no checkpoint")
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = T4Config(
        steps=args.steps,
        ctx=args.ctx,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        amp=args.amp,
        l1=args.l1,
        perc=args.perc,
        temporal_l1=args.temporal_l1,
        temporal_perc=args.temporal_perc,
        temporal_latent=args.temporal_latent,
        c=args.c,
        lambda_star=args.lambda_star,
        i_period=args.i_period,
        temporal_pairs=args.temporal_pairs,
        val_every=max(0, args.val_every),
        val_clips=args.val_clips,
        val_k_tx=args.val_k_tx,
        seed=args.seed,
    )
    cfg.weights().check()
    if not args.ar_ckpt and not (args.ar_random or args.ar_base_only):
        raise SystemExit("give --ar-ckpt (AR v0) or --ar-random (Gate 0 only)")
    if args.formal and cfg.perc <= 0:
        raise SystemExit(
            "a formal T4 run needs LPIPS (--perc > 0); install `lpips` first"
        )
    split = load_split(args.split)
    from .tok_train import _split_guard

    overlap = _split_guard(split, test_list=args.test_list, formal=args.formal)
    total_frames = int(split.get("clip_frames", 81))
    gop = args.i_period
    n_gops = max(1, total_frames // gop)

    perceptual = Perceptual(device=args.device) if cfg.perc or cfg.temporal_perc else None
    dists = try_dists(args.device, chunk=2)  # recorded, never a gate / loss

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    metrics_path = out / "metrics.jsonl"
    if log_path.exists() and not args.dry_run and not args.resume:
        raise FileExistsError(f"{log_path} exists; a new run needs a new --out")
    log = log_path.open("a", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    from .tok_inflate import set_temporal_chunk

    tok, vae = load_t4_tokenizer(
        args.vae, args.tokenizer_ckpt, device=args.device, chunk=args.temporal_chunk
    )
    n_chunk = set_temporal_chunk(vae, args.temporal_chunk)
    schedule = schedule_169()
    assert_schedule_169(schedule)
    grid = grid_169(gop)
    temporal = build_temporal(
        vae,
        args.model_args,
        args.ar_ckpt,
        grid=grid,
        i_period=gop,
        checkpoint_blocks=True,
        per_frame=True,
        encoder_trainable=True,
        random_init=args.ar_random,
        base_only=args.ar_base_only,
        model_type=args.model_type,
        pn=args.pn,
    )
    # the AR ckpt must cover every new parameter (r03 recipe); a silent partial
    # load would make the rate term score with a half-random model
    ar_report = getattr(temporal, "ar_report", None)
    if isinstance(ar_report, dict) and (ar_report.get("missing") or ar_report.get("unexpected")):
        raise SystemExit(f"AR ckpt mismatch: {json.dumps(ar_report)}")
    text = prepare_text(temporal.model, null_label(temporal.model, 1))

    say(
        json.dumps(
            {
                "config": asdict(cfg),
                "split": args.split,
                "tokenizer": tok.describe(),
                "ar": args.ar_ckpt,
                "ar_load": ar_report,
                "overlap": overlap,
                "temporal_chunk": args.temporal_chunk,
                "temporal_chunk_patched": int(n_chunk),
            }
        )
    )

    optimizer = torch.optim.AdamW(
        [p for p in vae.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    from .tok_train import load_checkpoint, save_checkpoint

    start_step = 0
    if args.resume:
        state = load_checkpoint(
            Path(args.resume), vae, optimizer, load_optimizer=not args.resume_model_only
        )
        start_step = state["step"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        say(f"resumed from {args.resume} at step {start_step}")

    rng = np.random.default_rng(cfg.seed)
    sampler = ClipSampler(split, root_key="train", frames=1, seed=cfg.seed)
    milestones = set(cfg.milestones())
    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def sample_target() -> tuple[str, int, int]:
        clip_path, _ = sampler.sample()
        gop_index = int(rng.integers(0, n_gops))
        clip_start = gop_index * gop
        target = int(rng.integers(1, gop))
        if clip_start + target >= total_frames:
            clip_start, target = 0, int(rng.integers(1, gop))
        return clip_path, clip_start, target

    for step in range(start_step, cfg.steps):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            say(f"wall guard: stopping at step {step}")
            break
        clip_path, clip_start, target = sample_target()
        frames_win, offset = load_t4_window(
            clip_path,
            target,
            cfg.ctx,
            clip_start=clip_start,
            total_frames=total_frames,
            device=args.device,
        )
        k_tx = int(rng.integers(1, len(schedule) + 1))
        plan = gop_plan(grid, k_tx, i_period=gop)
        temporal.plan = IPPlan(
            frames=grid.frames, num_scales=grid.num_scales, k_tx=k_tx, i_period=gop
        )

        if args.grad_ratio:
            ratio = gradient_ratio(
                vae,
                temporal,
                text,
                frames_win,
                schedule,
                plan,
                target,
                cfg,
                perceptual=perceptual,
                frame_offset=offset,
            )
            say(json.dumps({"grad_ratio": ratio}))
            log.close()
            return 0

        for group in optimizer.param_groups:
            group["lr"] = cfg.lr_at(step)
        stats = t4_step(
            vae,
            temporal,
            text,
            frames_win,
            schedule,
            plan,
            target,
            cfg,
            optimizer,
            perceptual=perceptual,
            frame_offset=offset,
        )
        stats["step"] = step
        stats["lr"] = cfg.lr_at(step)
        stats["elapsed_s"] = time.time() - started
        stats["clip_start"] = float(clip_start)
        if torch.cuda.is_available():
            stats["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(stats) + "\n")
        if step % cfg.log_every == 0 or step + 1 == cfg.steps:
            say(json.dumps(stats))

        if (
            not args.dry_run
            and cfg.val_every
            and step > 0
            and step % cfg.val_every == 0
            and cfg.val_k_tx
        ):
            if torch.cuda.is_available():
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            vae.eval()
            summary, _rows = validate_rollout(
                vae,
                temporal,
                text,
                split,
                grid_169(args.eval_frames),
                device=args.device,
                eval_frames=args.eval_frames,
                val_clips=cfg.val_clips,
                k_tx=int(cfg.val_k_tx),
                i_period=gop,
                perceptual=perceptual,
                dists=dists,
            )
            vae.train()
            with metrics_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"step": step, "val": summary}) + "\n")
            say(json.dumps({"step": step, "val": summary}))

        if (
            step + 1 in milestones
            and not args.dry_run
            and not args.no_checkpoints
            and not args.lambda_probe
        ):
            path = out / f"ckpt_step{step + 1}.pth"
            save_checkpoint(
                path,
                vae,
                optimizer,
                step + 1,
                cfg,
                {
                    "split": args.split,
                    "tokenizer_ckpt": args.tokenizer_ckpt,
                    "ar_ckpt": args.ar_ckpt,
                    "lambda_star": cfg.lambda_star,
                },
            )
            say(f"saved {path}")
        if args.dry_run:
            break

    if args.dry_run:
        say("dry-run: skipping final validation")
        log.close()
        return 0

    vae.eval()
    if cfg.val_k_tx:
        summary, rows = validate_rollout(
            vae,
            temporal,
            text,
            split,
            grid_169(args.eval_frames),
            device=args.device,
            eval_frames=args.eval_frames,
            val_clips=cfg.val_clips,
            k_tx=int(cfg.val_k_tx),
            i_period=gop,
            perceptual=perceptual,
            dists=dists,
        )
        say(json.dumps({"val": summary}))
        (out / "val.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    log.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
