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
from .tok_inflate import build_vae_3d, inflate_args, load_inflated, set_temporal_chunk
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
    dists: float = 0.0
    log_every: int = 10
    val_every: int = 250
    val_clips: int = 8
    seed: int = 0
    detach_ctx: bool = True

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
            dists=self.dists,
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
def detach_context(frames: torch.Tensor, ctx: int) -> torch.Tensor:
    """Truncated BPTT: context frames enter the forward as constants.

    Detaching the **input pixels** (not a hidden state, which the module does
    not expose) stops the gradient at the window boundary while the causal
    convs still consume the context values.  ``ctx=0`` is a no-op.
    """
    if ctx <= 0:
        return frames
    return torch.cat([frames[:, :, :ctx].detach(), frames[:, :, ctx:]], dim=2)


def train_step(
    vae,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    cfg: TrainConfig,
    optimizer: torch.optim.Optimizer,
    *,
    perceptual: Perceptual | None = None,
    dists=None,
    ctx: int | None = None,
) -> dict[str, float]:
    """Forward / backward / step on one causal window.

    ``frames`` is ``(1, 3, ctx + window, H, W)``.  The first ``ctx`` frames are
    context only (not in the loss) and are detached at the input pixels
    (``detach_ctx=True``), which is truncated BPTT; with ``detach_ctx=False``
    the gradient flows through them (recorded, not silent).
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

    frames_in = detach_context(frames, ctx) if cfg.detach_ctx else frames
    latents = encode_latents(vae, frames_in, temporal=True, autocast_dtype=cfg.amp_dtype)
    codes, residuals = quantize_latents(
        vae, latents, schedule, return_residuals=bool(cfg.entropy)
    )
    q_frames = [
        [codes.q_by_cell[(k, t)] for k in range(len(schedule))] for t in range(n_frames)
    ]
    summed = sum_codes(q_frames, schedule)
    recon = decode(vae, summed, temporal=True, autocast_dtype=cfg.amp_dtype)

    gt = frames[:, :, ctx:].detach()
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
    if weights.dists:
        if dists is None:
            raise ValueError("dists weight > 0 requires a Dists metric")
        parts["dists"] = dists(rec, gt)
        loss = loss + weights.dists * parts["dists"]
    if weights.temporal_l1 or weights.temporal_perc or weights.temporal_latent:
        mask = gop_pair_mask(n_frames, n_frames, batch=1, device=frames.device)
        if ctx > 0:
            # pairs that only cover context frames are not in the loss
            mask[:, : max(ctx - 1, 0)] = False
        # latent consistency: Δ(encoder feature) vs Δ(code-sum); both are
        # d-dim at the finest scale.  This is a consistency term, not a
        # reconstruction target (review 2026-12-07, P2-9).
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
    out["rate_scope"] = "full_scale"  # T3 transmits every scale; prefix-only is T4
    return out


# ----------------------------------------------------------------------
# validation (bits only)
# ----------------------------------------------------------------------
@torch.no_grad()
def validate_run(
    vae,
    split: dict,
    schedule,
    *,
    device,
    eval_frames: int,
    val_clips: int,
    perceptual: Perceptual | None = None,
    dists=None,
) -> tuple[dict, list[dict]]:
    """Fixed val clips, windowed, decoded from **bits** (no encoder tensors)."""
    rows = []
    for clip_path in split["val"][:val_clips]:
        raw = decode_clip(clip_path, eval_frames)
        frames = to_bcthw(frames_to_float(raw, device=device))
        rows.append(
            eval_clip(
                vae,
                frames,
                schedule,
                i_period=eval_frames,
                perceptual=perceptual,
                dists=dists,
            )
        )
    summary = mean_metrics(rows)
    summary["clips"] = len(rows)
    summary["frames"] = eval_frames
    return summary, rows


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
    t0: int | None = None,
    seek: bool = True,
) -> tuple[torch.Tensor, int]:
    """Decode one window with context; returns ``(1,3,ctx+window,H,W)``.

    ``t0`` pins the window start (the sampler's draw) instead of re-drawing.
    ``seek`` decodes from ``start`` instead of frame 0 (P2-12 throughput).
    """
    if t0 is None:
        start, offset = window_indices(total_frames, window, ctx, rng)
    else:
        if not 0 <= t0 <= total_frames - window:
            raise ValueError(f"t0={t0} outside [0, {total_frames - window}]")
        start = max(0, t0 - ctx)
        offset = t0 - start
    n = offset + window
    raw = decode_clip(clip_path, n, start, seek=seek and start > 0)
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


def load_checkpoint(
    path: Path, vae, optimizer=None, *, load_optimizer: bool = True
) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    vae.load_state_dict(blob["model"], strict=True)
    if load_optimizer and optimizer is not None and "optimizer" in blob:
        optimizer.load_state_dict(blob["optimizer"])
    return {"step": int(blob.get("step", 0)), "extra": blob.get("extra", {})}


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def _split_guard(split: dict, *, test_list: str | None = None, formal: bool = False) -> dict:
    from .data import find_overlap, list_test_files

    if split.get("source") != "progvc720":
        raise ValueError(f"unexpected split source {split.get('source')!r}")
    train, val = set(split["train"]), set(split["val"])
    overlap = train & val
    if overlap:
        raise ValueError(f"train/val overlap: {sorted(overlap)[:3]}")
    if not train or not val:
        raise ValueError("empty train or val split")
    prog = list(train) + list(val)
    if test_list:
        report = find_overlap(prog, list_test_files(test_list))
        if report["count"]:
            raise ValueError(
                f"progvc720 overlaps test set ({report['count']} clips, e.g. "
                f"{report['examples'][:3]}); refusing to train (AGENTS §7.5)"
            )
        return report
    if formal:
        raise ValueError(
            "a formal run needs --test-list (UVG / HEVC-B) for the no-overlap "
            "check; pass FORMAL=0 only for a smoke that will not be reported"
        )
    return {"overlap": "not_checked", "count": 0, "examples": []}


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
    parser.add_argument("--temporal-chunk", type=int, default=2,
                        help="3D conv temporal chunk (cuDNN workspace); 2 = W=2-like")
    parser.add_argument("--rec", type=float, default=1.0)
    parser.add_argument("--perc", type=float, default=0.0)
    parser.add_argument("--temporal-l1", type=float, default=0.0)
    parser.add_argument("--temporal-perc", type=float, default=0.0)
    parser.add_argument("--temporal-latent", type=float, default=0.0)
    parser.add_argument("--entropy", type=float, default=0.0)
    parser.add_argument("--entropy-gamma", type=float, default=1.0)
    parser.add_argument("--dists-loss", type=float, default=0.0)
    parser.add_argument("--i-period", type=int, default=None, help="default: one GOP/clip")
    parser.add_argument("--eval-frames", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=250,
                        help="periodic val interval (0 = final only)")
    parser.add_argument("--val-clips", type=int, default=8)
    parser.add_argument("--test-list", default=None, help="UVG / HEVC-B list or dir")
    parser.add_argument("--formal", action="store_true", help="require LPIPS + no-overlap")
    parser.add_argument("--ctx-backprop", action="store_true", help="do NOT detach ctx")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume-model-only", action="store_true",
                        help="load model weights only; fresh Adam (lower memory)")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="1 step, no checkpoint")
    parser.add_argument("--no-checkpoints", action="store_true",
                        help="skip milestone checkpoints (lambda sweep only)")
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
        dists=args.dists_loss,
        seed=args.seed,
        detach_ctx=not args.ctx_backprop,
        val_every=max(0, args.val_every),
        val_clips=args.val_clips,
    )
    cfg.weights().check()
    if args.formal and (cfg.perc <= 0 or cfg.temporal_perc <= 0):
        raise SystemExit(
            "T3-v1 formal requires LPIPS: set --perc > 0 and --temporal-perc > 0 "
            "(DESIGN_REPLY §1).  Install `lpips` first; do not report a no-LPIPS "
            "run as T3-v1."
        )
    split = load_split(args.split)
    overlap = _split_guard(split, test_list=args.test_list, formal=args.formal)
    total_frames = int(split.get("clip_frames", 81))
    perceptual = None
    if cfg.perc or cfg.temporal_perc:
        # fail before loading 1.5 GB when lpips is missing
        perceptual = Perceptual(device=args.device)
    if args.i_period is not None and args.i_period < total_frames:
        raise NotImplementedError(
            "periodic I frames inside a training window are not implemented; "
            "T3 uses one GOP per clip (i_period=frames). Eval supports periodic I."
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    metrics_path = out / "metrics.jsonl"
    if log_path.exists() and not args.dry_run and not args.resume:
        raise FileExistsError(f"{log_path} exists; new run needs a new --out")
    # a resume appends to the same run log; never truncates it
    log = log_path.open("a", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    say(json.dumps({"config": asdict(cfg), "split": args.split, "vae": args.vae,
                    "overlap": overlap, "formal": bool(args.formal)}))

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
    n_chunk = set_temporal_chunk(vae3d, args.temporal_chunk)
    say(json.dumps({"load": report.as_dict(), "inflate": inflate.as_dict(),
                    "temporal_chunk": args.temporal_chunk, "conv3d_patched": n_chunk}))

    dists = try_dists(args.device, chunk=2)

    optimizer = torch.optim.AdamW(
        [p for p in vae3d.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    start_step = 0
    if args.resume:
        state = load_checkpoint(
            Path(args.resume),
            vae3d,
            optimizer,
            load_optimizer=not args.resume_model_only,
        )
        start_step = state["step"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        say(
            f"resumed from {args.resume} at step {start_step} "
            f"(model_only={bool(args.resume_model_only)})"
        )

    rng = np.random.default_rng(cfg.seed)
    sampler = ClipSampler(split, root_key="train", frames=cfg.window, seed=cfg.seed)
    milestones = set(cfg.milestones())
    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, cfg.steps):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            say(f"wall guard: stopping at step {step}")
            break
        clip_path, t0 = sampler.sample()
        frames, offset = load_window(
            clip_path,
            cfg.window,
            cfg.ctx,
            rng,
            device=args.device,
            total_frames=total_frames,
            t0=t0,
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
            dists=dists,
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
        if (
            not args.dry_run
            and cfg.val_every
            and step > 0
            and step % cfg.val_every == 0
        ):
            if torch.cuda.is_available():
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            val_summary, _ = validate_run(
                vae3d,
                split,
                schedule,
                device=args.device,
                eval_frames=args.eval_frames,
                val_clips=cfg.val_clips,
                perceptual=perceptual,
                dists=dists,
            )
            with metrics_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"step": step, "val": val_summary}) + "\n")
            say(json.dumps({"step": step, "val": val_summary}))
        if step + 1 in milestones and not args.dry_run and not args.no_checkpoints:
            path = out / f"ckpt_step{step + 1}.pth"
            save_checkpoint(path, vae3d, optimizer, step + 1, cfg, {"split": args.split})
            say(f"saved {path}")
        if args.dry_run:
            break

    if args.dry_run:
        say("dry-run: skipping final validation")
        log.close()
        return 0

    summary, val_rows = validate_run(
        vae3d,
        split,
        schedule,
        device=args.device,
        eval_frames=args.eval_frames,
        val_clips=cfg.val_clips,
        perceptual=perceptual,
        dists=dists,
    )
    say(json.dumps({"val": summary}))
    (out / "val.json").write_text(json.dumps(val_rows, indent=2), encoding="utf-8")
    log.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
