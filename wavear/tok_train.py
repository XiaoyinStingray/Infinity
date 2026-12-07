"""T3 temporal-aware tokenizer training (PLAN §3.2, DESIGN_REPLY §7/§9).

The training unit is a causal window: ``ctx`` context frames (no loss) followed
by ``window`` loss frames.  ``W=8`` is the default because the 720p 3D VAE does
not fit ``T=33`` with activations on 24 GB (the smoke tool measures the peaks).
Eval is still a full clip (``T=33``) decoded **from bits**, GOP by GOP.

The loop is written to be reviewable before it is run: :func:`train_step` and
:func:`eval_clip` are pure functions and CPU-tested on the tiny model.

No GAN / LeCAM (T3-v1, DESIGN_REPLY §1); entropy uses the repo's BSQ term.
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
from .tok_inflate import build_vae_3d, inflate_args, load_inflated
from .tok_loss import (
    entropy_loss,
    gop_pair_mask,
    perceptual_loss,
    rec_loss,
    temporal_loss,
    TokLossWeights,
)
from .tok_metrics import Perceptual, mean_metrics, rate_of, recon_metrics, try_dists
from .tok_vae import (
    assert_identity_quantizer,
    assert_quantizer_contract,
    assert_schedule_169,
    bits_to_q,
    decode,
    encode_latents,
    quantize_latents,
    schedule_169,
    sum_codes,
    to_bcthw,
)


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 5000
    window: int = 8
    ctx: int = 2
    batch: int = 1
    lr: float = 1e-5
    lr_min: float = 1e-6
    warmup: int = 200
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    amp: str = "bf16"  # "bf16" / "fp32"
    rec: float = 1.0
    perc: float = 0.0
    temporal_l1: float = 0.0
    temporal_perc: float = 0.0
    temporal_latent: float = 0.0
    entropy: float = 0.0
    entropy_gamma: float = 1.0
    log_every: int = 10
    val_every: int = 250
    val_clips: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.steps < 1 or self.window < 1:
            raise ValueError("steps / window must be >= 1")
        if self.ctx < 0:
            raise ValueError("ctx must be >= 0")
        if self.batch != 1:
            raise ValueError(
                "T3 trains batch=1 (720p 3D VAE); accumulate gradients instead"
            )
        if self.amp not in ("bf16", "fp32"):
            raise ValueError(f"amp must be bf16/fp32, got {self.amp!r}")
        if self.rec < 0 or self.perc < 0 or self.entropy < 0:
            raise ValueError("loss weights must be >= 0")
        if self.entropy and self.entropy_gamma < 0:
            raise ValueError("entropy_gamma must be >= 0")

    # ------------------------------------------------------------------
    @property
    def amp_dtype(self) -> torch.dtype | None:
        return torch.bfloat16 if self.amp == "bf16" else None

    def weights(self) -> TokLossWeights:
        return TokLossWeights(
            rec=self.rec,
            perc=self.perc,
            temporal_l1=self.temporal_l1,
            temporal_perc=self.temporal_perc,
            temporal_latent=self.temporal_latent,
            entropy=self.entropy,
            entropy_gamma=self.entropy_gamma,
        )

    def lr_at(self, step: int) -> float:
        """Linear warmup + cosine to ``lr_min``."""
        if step < self.warmup:
            return self.lr * (step + 1) / max(self.warmup, 1)
        span = max(self.steps - self.warmup, 1)
        progress = min(max((step - self.warmup) / span, 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1 + math.cos(math.pi * progress))

    def milestones(self) -> tuple[int, ...]:
        """AGENTS §7.8: 1/4, 2/4, 4/4 only."""
        return tuple(sorted({max(1, self.steps // 4), max(1, self.steps // 2), self.steps}))


# ----------------------------------------------------------------------
# one training step
# ----------------------------------------------------------------------
def train_step(
    vae,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    cfg: TrainConfig,
    optimizer: torch.optim.Optimizer,
    *,
    perceptual: Perceptual | None = None,
    ctx: int | None = None,
) -> dict[str, float]:
    """Forward / backward / step on one causal window.

    ``frames`` is ``(1, 3, ctx + window, H, W)``.  The first ``ctx`` frames are
    context only (not in the loss); the model still backprops through them
    (truncated-BPTT is a Phase-B option, not silently assumed).
    """
    ctx = cfg.ctx if ctx is None else ctx
    if frames.ndim != 5 or frames.shape[0] != 1:
        raise ValueError(f"frames must be (1,3,T,H,W), got {tuple(frames.shape)}")
    n_frames = frames.shape[2]
    if n_frames != ctx + cfg.window:
        raise ValueError(
            f"frames has T={n_frames}, expected ctx({ctx}) + window({cfg.window})"
        )

    vae.train()
    optimizer.zero_grad(set_to_none=True)

    latents = encode_latents(vae, frames, temporal=True, autocast_dtype=cfg.amp_dtype)
    codes, residuals = quantize_latents(
        vae, latents, schedule, return_residuals=bool(cfg.entropy)
    )
    q_frames = [
        [codes.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(n_frames)
    ]
    summed = sum_codes(q_frames, schedule)
    recon = decode(vae, summed, temporal=True, autocast_dtype=cfg.amp_dtype)

    gt = frames[:, :, ctx:]
    rec = recon[:, :, ctx:]
    weights = cfg.weights()
    parts: dict[str, torch.Tensor] = {}
    loss = frames.new_zeros(())

    if weights.rec:
        parts["rec"] = rec_loss(gt, rec)
        loss = loss + weights.rec * parts["rec"]
    if weights.perc:
        parts["perc"] = perceptual_loss(gt, rec, perceptual)
        loss = loss + weights.perc * parts["perc"]
    if weights.temporal_l1 or weights.temporal_perc or weights.temporal_latent:
        mask = gop_pair_mask(n_frames, n_frames, batch=1, device=frames.device)
        if ctx > 0:
            # pairs that only cover context frames are not in the loss
            mask[:, : max(ctx - 1, 0)] = False
        parts.update(
            temporal_loss(
                frames,
                recon,
                perceptual=perceptual,
                gop_mask=mask,
                latent_gt=latents,
                latent_rec=summed,
                w_l1=weights.temporal_l1,
                w_perc=weights.temporal_perc,
                w_latent=weights.temporal_latent,
            )
        )
        loss = loss + parts["temporal"]
    if weights.entropy:
        ent = entropy_loss(
            vae.quantizer.lfq, residuals[ctx:], gamma=weights.entropy_gamma
        )
        parts.update(ent)
        loss = loss + weights.entropy * ent["entropy"]

    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for p in vae.parameters() if p.requires_grad], cfg.grad_clip
    )
    optimizer.step()

    out = {"total": float(loss.detach().item())}
    for key, value in parts.items():
        out[key] = float(value.detach().item())
    out["grad_norm"] = float(
        grad_norm if isinstance(grad_norm, (int, float)) else grad_norm.item()
    )
    out["frames"] = float(n_frames)
    out["nominal_bits_per_frame"] = float(
        sum(int(codes.bits_by_cell[(k, 0)].numel()) for k in range(len(schedule)))
    )
    return out


# ----------------------------------------------------------------------
# eval (bits only)
# ----------------------------------------------------------------------
@torch.no_grad()
def eval_clip(
    vae,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    *,
    i_period: int,
    perceptual: Perceptual | None = None,
    dists=None,
) -> dict[str, float | None]:
    """Full-clip reconstruction from **bits** (encoder output never decoded)."""
    from .tok_vae import decode_codes_gop, encode_clip_gop

    vae.eval()
    codes, _ = encode_clip_gop(
        vae, frames, schedule, temporal=True, i_period=i_period
    )
    from_bits = bits_to_q(codes, vae)
    recon = decode_codes_gop(
        vae, from_bits, temporal=True, i_period=i_period
    )
    metrics = recon_metrics(frames, recon, perceptual=perceptual, dists=dists)
    b, _, t, h, w = frames.shape
    rate = rate_of(
        codes.bits_by_cell,
        height=h,
        width=w,
        frames=t,
        num_scales=len(schedule),
    )
    out = metrics.as_dict()
    out.update(rate.as_dict())
    return out


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def window_indices(total: int, window: int, ctx: int, rng) -> tuple[int, int]:
    """Random window ``[t0, t0+window)`` and the decoded start with context."""
    if total < window:
        raise ValueError(f"clip has {total} frames, window is {window}")
    t0 = int(rng.integers(0, total - window + 1))
    start = max(0, t0 - ctx)
    return start, t0 - start


def load_window(
    clip_path: str,
    window: int,
    ctx: int,
    rng,
    *,
    device: str | torch.device = "cuda",
    total_frames: int = 81,
) -> tuple[torch.Tensor, int]:
    """Decode one window with context; returns ``(1,3,ctx+window,H,W)``."""
    start, offset = window_indices(total_frames, window, ctx, rng)
    n = offset + window
    raw = decode_clip(clip_path, n, start)
    return to_bcthw(frames_to_float(raw, device=device)), offset


# ----------------------------------------------------------------------
# checkpoint helpers
# ----------------------------------------------------------------------
def save_checkpoint(path: Path, vae, optimizer, step: int, cfg: TrainConfig, extra: dict) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; never overwrite a checkpoint (AGENTS §7.8)")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": vae.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
            "extra": extra,
        },
        path,
    )


def load_checkpoint(path: Path, vae, optimizer=None) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    vae.load_state_dict(blob["model"], strict=True)
    if optimizer is not None and "optimizer" in blob:
        optimizer.load_state_dict(blob["optimizer"])
    return {"step": int(blob.get("step", 0)), "extra": blob.get("extra", {})}


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def _split_guard(split: dict) -> None:
    if split.get("source") != "progvc720":
        raise ValueError(f"unexpected split source {split.get('source')!r}")
    train, val = set(split["train"]), set(split["val"])
    overlap = train & val
    if overlap:
        raise ValueError(f"train/val overlap: {sorted(overlap)[:3]}")
    if not train or not val:
        raise ValueError("empty train or val split")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="T3 temporal-aware tokenizer fine-tune")
    parser.add_argument("--vae", required=True, help="infinity_vae_d32reg.pth")
    parser.add_argument("--split", required=True, help="frozen progvc720_split.json")
    parser.add_argument("--out", required=True, help="exp/<run_id>")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--ctx", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--amp", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--rec", type=float, default=1.0)
    parser.add_argument("--perc", type=float, default=0.0)
    parser.add_argument("--temporal-l1", type=float, default=0.0)
    parser.add_argument("--temporal-perc", type=float, default=0.0)
    parser.add_argument("--temporal-latent", type=float, default=0.0)
    parser.add_argument("--entropy", type=float, default=0.0)
    parser.add_argument("--entropy-gamma", type=float, default=1.0)
    parser.add_argument("--i-period", type=int, default=None, help="default: one GOP/clip")
    parser.add_argument("--eval-frames", type=int, default=33)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="1 step, no checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        steps=args.steps,
        window=args.window,
        ctx=args.ctx,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup=args.warmup,
        amp=args.amp,
        rec=args.rec,
        perc=args.perc,
        temporal_l1=args.temporal_l1,
        temporal_perc=args.temporal_perc,
        temporal_latent=args.temporal_latent,
        entropy=args.entropy,
        entropy_gamma=args.entropy_gamma,
        seed=args.seed,
    )
    cfg.weights().check()
    split = load_split(args.split)
    _split_guard(split)
    total_frames = int(split.get("clip_frames", 81))
    if args.i_period is not None and args.i_period < total_frames:
        raise NotImplementedError(
            "periodic I frames inside a training window are not implemented; "
            "T3 uses one GOP per clip (i_period=frames). Eval supports periodic I."
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    metrics_path = out / "metrics.jsonl"
    if log_path.exists() and not args.dry_run:
        raise FileExistsError(f"{log_path} exists; new run needs a new --out")
    log = log_path.open("a", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    say(json.dumps({"config": asdict(cfg), "split": args.split, "vae": args.vae}))

    # model: 2D load -> 3D inflation (last temporal slice)
    from .tok_vae import load_vae_2d

    vae2d, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(f"VAE load failed: {json.dumps(report.as_dict())}")
    assert_identity_quantizer(vae2d)
    assert_quantizer_contract(vae2d)
    schedule = schedule_169()
    assert_schedule_169(schedule)
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=True).to(args.device)
    inflate = load_inflated(vae2d, vae3d)
    say(json.dumps({"load": report.as_dict(), "inflate": inflate.as_dict()}))

    perceptual = None
    if cfg.perc or cfg.temporal_perc:
        perceptual = Perceptual(device=args.device)
    dists = try_dists(args.device)

    optimizer = torch.optim.AdamW(
        [p for p in vae3d.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    start_step = 0
    if args.resume:
        state = load_checkpoint(Path(args.resume), vae3d, optimizer)
        start_step = state["step"]
        say(f"resumed from {args.resume} at step {start_step}")

    rng = np.random.default_rng(cfg.seed)
    sampler = ClipSampler(split, root_key="train", frames=total_frames, seed=cfg.seed)
    milestones = set(cfg.milestones())
    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, cfg.steps):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            say(f"wall guard: stopping at step {step}")
            break
        clip_path, _ = sampler.sample()
        frames, offset = load_window(
            clip_path, cfg.window, cfg.ctx, rng, device=args.device, total_frames=total_frames
        )
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr_at(step)
        stats = train_step(
            vae3d,
            frames,
            schedule,
            cfg,
            optimizer,
            perceptual=perceptual,
            ctx=offset,
        )
        stats["step"] = step
        stats["lr"] = cfg.lr_at(step)
        stats["elapsed_s"] = time.time() - started
        if torch.cuda.is_available():
            stats["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(stats) + "\n")
        if step % cfg.log_every == 0 or step + 1 == cfg.steps:
            say(json.dumps(stats))
        if step + 1 in milestones and not args.dry_run:
            path = out / f"ckpt_step{step + 1}.pth"
            save_checkpoint(path, vae3d, optimizer, step + 1, cfg, {"split": args.split})
            say(f"saved {path}")
        if args.dry_run:
            break

    # final validation (bits-only), fixed val clips
    val_rows = []
    val_frames = max(1, min(args.eval_frames, total_frames))
    for clip_path in split["val"][: cfg.val_clips]:
        raw = decode_clip(clip_path, val_frames)
        frames = to_bcthw(frames_to_float(raw, device=args.device))
        val_rows.append(
            eval_clip(
                vae3d,
                frames,
                schedule,
                i_period=total_frames if args.i_period is None else args.i_period,
                perceptual=perceptual,
                dists=dists,
            )
        )
    summary = mean_metrics(val_rows)
    summary["clips"] = len(val_rows)
    say(json.dumps({"val": summary}))
    (out / "val.json").write_text(json.dumps(val_rows, indent=2), encoding="utf-8")
    log.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
