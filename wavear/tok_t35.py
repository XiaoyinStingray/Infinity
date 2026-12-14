"""T3.5 decoder-only repair (PLAN_T35_DECODER_REPAIR §4).

The T3-20k 3D decoder drifts to a biased steady state when the **same codes**
repeat (`LPIPS(rec_t, rec_0)` 0.126-0.189) even though consecutive frames differ
by only ~0.004.  T3.5 trains **only the past temporal slices** of the decoder's
``Conv3d`` weights, so that

* the current-frame slice ``W[..., -1]`` stays bit-identical -> **T=1 is
  bit-identical to T3** (past slices only multiply zero padding there),
* encoder + quantizer stay frozen -> ``q/bits`` and bpp are unchanged,
* the AR (trained on codes) is untouched.

Training mixes three variants per step (PLAN §4.2):

```text
static  q_t = q_0            target rec_0 (T=1 decode)        | constant output
prev    q_t = q_{t-1}^orig   target teacher_real_rec[t-1]     | one-frame delay
real    q_t = q_t            target x_t (+ frozen teacher LPIPS guard)
```

No batch sampling: every step uses all three, with fixed mixing weights
(0.5 / 0.25 / 0.25), and backprops them **one at a time** so only one decoder
graph is alive at once (W=4 fits an 80 GiB card).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from .data import ClipSampler, load_split
from .tok_metrics import Perceptual, recon_metrics, try_dists
from .tok_train import load_window, save_checkpoint
from .tok_vae import (
    ClipCodes,
    decode,
    encode_clip,
    schedule_169,
    sum_codes_from_cells,
    to_bcthw,
)


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------
@dataclass
class T35Config:
    steps: int = 500
    window: int = 4
    lr: float = 1.5e-5
    warmup: int = 50
    grad_clip: float = 1.0
    amp: str = "bf16"
    temporal_chunk: int = 2
    w_real: float = 0.5
    w_static: float = 0.25
    w_prev: float = 0.25
    lambda_teacher: float = 0.75
    lambda_static: float = 1.0
    lambda_prev: float = 0.5
    l1: float = 1.0
    perc: float = 0.1
    log_every: int = 10
    gate_every: int = 250
    gate_clips: int = 3
    milestones_override: tuple[int, ...] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.steps < 1 or self.window < 2:
            raise ValueError("steps >= 1 and window >= 2 (static/prev need t-1)")
        if self.amp not in ("bf16", "fp32"):
            raise ValueError(f"amp must be bf16/fp32, got {self.amp!r}")
        for name in ("w_real", "w_static", "w_prev", "lambda_teacher", "lambda_static", "lambda_prev"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if min(self.w_real, self.w_static, self.w_prev) < 0:
            raise ValueError("mixing weights must be >= 0")
        if self.w_real <= 0:
            raise ValueError(
                "w_real must be > 0: without the real domain the static terms "
                "flatten the temporal branch and t-LPIPS collapses"
            )

    @property
    def amp_dtype(self) -> torch.dtype | None:
        return torch.bfloat16 if self.amp == "bf16" else None

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * (step + 1) / max(self.warmup, 1)
        span = max(self.steps - self.warmup, 1)
        progress = min(max((step - self.warmup) / span, 0.0), 1.0)
        return 0.5 * self.lr * (1 + math.cos(math.pi * progress))

    def milestones(self) -> tuple[int, ...]:
        """PLAN §4.4: 250 / 500 / 1000 (capped by ``steps``).

        ``milestones_override`` exists for a continuation: 1/4 and 2/4 of the
        *absolute* step count are already behind us, so the interesting points
        (e.g. 1250 / 1500) have to be named.
        """
        if self.milestones_override:
            return tuple(sorted({int(m) for m in self.milestones_override if m >= 1}))
        return tuple(sorted({m for m in (250, 500, 1000) if m <= self.steps} | {self.steps}))


# ----------------------------------------------------------------------
# freezing: decoder past slices only
# ----------------------------------------------------------------------
def conv3d_weights(module: nn.Module) -> list[tuple[str, nn.Conv3d]]:
    return [(name, m) for name, m in module.named_modules() if isinstance(m, nn.Conv3d)]


def freeze_decoder_past_only(decoder: nn.Module) -> dict[str, object]:
    """Freeze everything; train only ``Conv3d.weight[..., :-1, :, :]``.

    The backward hook zeroes the current-slice gradient, so even an optimizer
    that ignores ``requires_grad`` cannot move ``W[..., -1]``.  Norm / bias stay
    frozen (``requires_grad=False`` and absent from the returned parameter list).
    """
    decoder.requires_grad_(False)
    params: list[nn.Parameter] = []
    convs = 0
    for _, conv in conv3d_weights(decoder):
        weight = conv.weight
        if weight.ndim != 5:
            raise ValueError(f"expected Conv3d weight, got {tuple(weight.shape)}")
        if weight.shape[2] < 2:
            # temporal kernel 1: nothing to repair, keep frozen
            continue
        weight.requires_grad_(True)
        weight.register_hook(_past_only_hook)
        params.append(weight)
        convs += 1
    total = sum(p.numel() for p in params)
    return {"convs": convs, "trainable_tensors": len(params), "trainable_params": total}


def _past_only_hook(grad: torch.Tensor) -> torch.Tensor:
    out = grad.clone()
    out[..., -1, :, :] = 0
    return out


def frozen_teacher(vae: nn.Module) -> nn.Module:
    """Deepcopy **before** the hooks are registered; used under ``no_grad``."""
    teacher = copy.deepcopy(vae)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def load_teacher(vae_path: str, ckpt: str, *, chunk: int, device: str) -> nn.Module:
    """Teacher from its **own** package (never the model being repaired).

    ``frozen_teacher(vae)`` is only correct for a fresh run: on a resume the
    loaded model is already repaired, so a deepcopy would make the teacher term
    ``LPIPS(x, x) = 0`` and silently drop the real-domain anchor (this happened
    on the 1000 -> 1500 continuation).
    """
    from .tokenizer import load_tokenizer

    tok = load_tokenizer(vae_path, ckpt=ckpt, chunk=chunk, device=device, amp="bf16")
    tok.vae.eval()
    tok.vae.requires_grad_(False)
    return tok.vae


# ----------------------------------------------------------------------
# variants
# ----------------------------------------------------------------------
def variant_codes(codes: ClipCodes, mode: str) -> ClipCodes:
    """``static`` repeats frame 0, ``prev`` shifts by one frame (not transitive)."""
    frames = sorted({t for _, t in codes.q_by_cell})
    if frames != list(range(len(frames))):
        raise ValueError(f"variant_codes needs frames 0..n-1, got {frames[:3]}...")
    if mode == "real":
        return codes
    q: dict = {}
    bits: dict = {}
    for (k, t), value in codes.q_by_cell.items():
        if mode == "static":
            src = 0 if t >= 1 else t
        elif mode == "prev":
            src = t - 1 if t >= 1 else t
        else:
            raise ValueError(f"mode must be real/static/prev, got {mode!r}")
        q[(k, t)] = codes.q_by_cell[(k, src)]
        bits[(k, t)] = codes.bits_by_cell[(k, src)]
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=codes.scale_schedule)


def single_frame_rec(vae, codes: ClipCodes, t: int = 0) -> torch.Tensor:
    """T=1 decode of one frame's cells (past slices only multiply zero padding)."""
    frame = ClipCodes(
        q_by_cell={cell: q for cell, q in codes.q_by_cell.items() if cell[1] == t},
        bits_by_cell={},
        scale_schedule=codes.scale_schedule,
    )
    summed = sum_codes_from_cells(frame, frames=(t,))
    return decode(vae, summed, temporal=True)


# ----------------------------------------------------------------------
# one step
# ----------------------------------------------------------------------
def t35_step(
    vae,
    teacher,
    frames: torch.Tensor,
    schedule,
    cfg: T35Config,
    optimizer: torch.optim.Optimizer,
    *,
    perceptual: Perceptual | None = None,
) -> dict[str, float]:
    """Encode once, then backprop real / static / prev separately."""
    if frames.ndim != 5 or frames.shape[2] != cfg.window:
        raise ValueError(f"frames must be (1,3,{cfg.window},H,W), got {tuple(frames.shape)}")
    if perceptual is None and (cfg.perc > 0 or cfg.lambda_teacher > 0):
        raise ValueError(
            "T3.5 needs LPIPS (the gate is LPIPS-based and the teacher term is "
            "a perceptual guard); pass perc=0 / lambda_teacher=0 only for a "
            "structural (CPU) test"
        )
    optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        codes, _ = encode_clip(
            vae, frames, schedule, temporal=True, autocast_dtype=cfg.amp_dtype
        )
        # the teacher is the frozen T3 decoder: it keeps the real domain anchored
        # while the trainable past slices move
        real_rec_teacher = decode(
            teacher, sum_codes_from_cells(codes), temporal=True
        ).detach()
        rec0 = single_frame_rec(teacher, codes, 0).detach()

    real_codes = sum_codes_from_cells(codes)
    static_codes = sum_codes_from_cells(variant_codes(codes, "static"))
    prev_codes = sum_codes_from_cells(variant_codes(codes, "prev"))

    parts: dict[str, float] = {}
    # one decoder graph at a time: building all three losses first would keep
    # three W-frame activation sets alive (that is what OOM'd a 24 GiB card)
    total = 0.0
    terms = (
        (
            "real",
            real_codes,
            frames,
            None,
            real_rec_teacher,
            cfg.lambda_teacher,
            cfg.w_real,
            0,
        ),
        (
            "static",
            static_codes,
            frames,
            rec0.expand(-1, -1, cfg.window - 1, -1, -1),
            None,
            0.0,
            cfg.w_static * cfg.lambda_static,
            1,
        ),
        (
            "prev",
            prev_codes,
            frames,
            real_rec_teacher[:, :, :-1],
            None,
            0.0,
            cfg.w_prev * cfg.lambda_prev,
            1,
        ),
    )
    for prefix, summed, gt, fixed, teacher_t, lam_t, weight, from_frame in terms:
        loss = _variant_loss(
            vae,
            summed,
            gt,
            cfg,
            perceptual,
            parts,
            prefix=prefix,
            fixed_target=fixed,
            teacher_target=teacher_t,
            lambda_teacher=lam_t,
            from_frame=from_frame,
        ) * weight
        total += float(loss.detach())
        loss.backward()
        del loss
    params = [p for p in vae.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
    optimizer.step()

    out = dict(parts)
    out["total"] = total
    out["grad_norm"] = float(
        grad_norm if isinstance(grad_norm, (int, float)) else grad_norm.item()
    )
    out["window"] = float(cfg.window)
    return out


def _variant_loss(
    vae,
    summed: torch.Tensor,
    gt: torch.Tensor,
    cfg: T35Config,
    perceptual: Perceptual,
    parts: dict[str, float],
    *,
    prefix: str,
    fixed_target: torch.Tensor | None = None,
    teacher_target: torch.Tensor | None = None,
    lambda_teacher: float = 0.0,
    from_frame: int = 0,
) -> torch.Tensor:
    rec = decode(vae, summed, temporal=True, autocast_dtype=cfg.amp_dtype)
    # the static/prev variants keep frame 0 real (it is the anchor); only t >= 1
    # is constrained, so compare from ``from_frame`` on
    rec = rec[:, :, from_frame:]
    gt = gt[:, :, from_frame:]
    target = fixed_target if fixed_target is not None else gt
    l1 = (rec - target).abs().mean()
    loss = cfg.l1 * l1
    parts[f"{prefix}/l1"] = float(l1.detach())
    if cfg.perc:
        perc = perceptual(rec, target)
        loss = loss + cfg.perc * perc
        parts[f"{prefix}/lpips"] = float(perc.detach())
    if lambda_teacher and teacher_target is not None:
        guard = perceptual(rec, teacher_target)
        loss = loss + lambda_teacher * guard
        parts[f"{prefix}/teacher"] = float(guard.detach())
    return loss


# ----------------------------------------------------------------------
# static gate (same readout as AR ask (a)+(b))
# ----------------------------------------------------------------------
@torch.no_grad()
def static_gate(vae, frames: torch.Tensor, schedule, *, perceptual) -> dict[str, float]:
    """Duplicated frame-0 codes: drift to frame 0, flicker, and copy floor."""
    codes, _ = encode_clip(vae, frames, schedule, temporal=True, autocast_dtype=None)
    copied = variant_codes(codes, "static")
    rec = decode(vae, sum_codes_from_cells(copied), temporal=True)
    to0 = [float(perceptual(rec[:, :, t : t + 1], rec[:, :, 0:1])) for t in range(1, rec.shape[2])]
    prev = [
        float(perceptual(rec[:, :, t : t + 1], rec[:, :, t - 1 : t]))
        for t in range(1, rec.shape[2])
    ]
    metrics = recon_metrics(frames, rec, perceptual=perceptual).as_dict()
    return {
        "to_frame0_mean": sum(to0) / len(to0),
        "to_frame0_max": max(to0),
        "to_prev_mean": sum(prev) / len(prev),
        "copy_lpips": metrics["lpips"],
        "copy_psnr": metrics["psnr"],
        "copy_t_lpips": metrics["t_lpips"],
    }


def chunk_check(
    vae_path: str,
    ckpt: str,
    frames: torch.Tensor,
    schedule,
    *,
    perceptual,
    chunks: tuple[int, ...] = (2, 4),
) -> dict:
    """H1 pre-flight: decoding must not depend on ``temporal_chunk``.

    Two freshly built models, same duplicated codes.  Do **not** use a chunk
    equal to the clip length: a 3D conv over that many slices asks cuDNN for a
    ~200 GiB workspace (the reason T3 pins ``temporal_chunk=2``).
    """
    from .tokenizer import load_tokenizer

    results = {}
    recs = {}
    for chunk in chunks:
        tok = load_tokenizer(vae_path, ckpt=ckpt, chunk=chunk, device="cuda", amp="bf16")
        tok.vae.eval()
        gate = static_gate(tok.vae, frames, schedule, perceptual=perceptual)
        results[str(chunk)] = gate
        codes, _ = encode_clip(tok.vae, frames, schedule, temporal=True, autocast_dtype=None)
        recs[chunk] = decode(
            tok.vae, sum_codes_from_cells(variant_codes(codes, "static")), temporal=True
        )
        del tok
        torch.cuda.empty_cache()
    first, second = chunks[0], chunks[1]
    diff = float((recs[first] - recs[second]).abs().max())
    return {
        f"chunk{first}": results[str(first)],
        f"chunk{second}": results[str(second)],
        "chunks": list(chunks),
        "max_abs_diff": diff,
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T3.5 decoder-only repair")
    p.add_argument("--vae", required=True)
    p.add_argument("--ckpt", required=True, help="T3-20k package (frozen encoder)")
    p.add_argument("--teacher-ckpt", default=None,
                   help="frozen teacher package (default: --ckpt; a resume MUST "
                        "pass the original T3 package explicitly)")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--amp", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--temporal-chunk", type=int, default=2)
    p.add_argument("--w-real", type=float, default=0.5)
    p.add_argument("--w-static", type=float, default=0.25)
    p.add_argument("--w-prev", type=float, default=0.25)
    p.add_argument("--lambda-teacher", type=float, default=0.75)
    p.add_argument("--lambda-static", type=float, default=1.0)
    p.add_argument("--lambda-prev", type=float, default=0.5)
    p.add_argument("--perc", type=float, default=0.1)
    p.add_argument("--milestones", default=None,
                   help="comma list of steps to checkpoint (default 1/4, 2/4, 4/4)")
    p.add_argument("--gate-every", type=int, default=250)
    p.add_argument("--gate-clips", type=int, default=3)
    p.add_argument("--eval-frames", type=int, default=17)
    p.add_argument("--chunk-check", action="store_true", help="H1 pre-flight only, then exit")
    p.add_argument("--resume", default=None)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def _load_clips(paths, eval_frames: int, device: str) -> list[torch.Tensor]:
    from .data import decode_clip

    out = []
    for path in paths:
        raw = decode_clip(path, eval_frames)
        out.append(to_bcthw((raw.float() / 127.5 - 1.0).unsqueeze(0)).to(device))
    return out


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = T35Config(
        steps=args.steps,
        window=args.window,
        lr=args.lr,
        warmup=args.warmup,
        amp=args.amp,
        temporal_chunk=args.temporal_chunk,
        w_real=args.w_real,
        w_static=args.w_static,
        w_prev=args.w_prev,
        lambda_teacher=args.lambda_teacher,
        lambda_static=args.lambda_static,
        lambda_prev=args.lambda_prev,
        perc=args.perc,
        gate_every=args.gate_every,
        gate_clips=args.gate_clips,
        milestones_override=(
            tuple(int(x) for x in args.milestones.replace("+", ",").split(",") if x.strip())
            if args.milestones
            else None
        ),
        seed=args.seed,
    )
    schedule = schedule_169()
    split = load_split(args.split)
    device = "cuda"
    perceptual = Perceptual(device=device)

    if args.chunk_check:
        frames = _load_clips([split["val"][0]], args.eval_frames, device)[0]
        report = chunk_check(args.vae, args.ckpt, frames, schedule, perceptual=perceptual)
        print(json.dumps(report, indent=2))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    from .tokenizer import load_tokenizer
    from .tok_inflate import set_temporal_chunk

    tok = load_tokenizer(args.vae, ckpt=args.ckpt, chunk=args.temporal_chunk, device=device, amp="bf16")
    vae = tok.vae
    import os as _os

    teacher_ckpt = args.teacher_ckpt or args.ckpt
    same_package = _os.path.realpath(teacher_ckpt) == _os.path.realpath(args.ckpt)
    if args.resume and same_package and args.teacher_ckpt is not None:
        raise SystemExit(
            "a resume needs --teacher-ckpt pointing at the ORIGINAL T3 package: "
            "the resumed model is already repaired, so using it as the teacher "
            "makes the term LPIPS(x, x) = 0"
        )
    if args.resume and args.teacher_ckpt is None:
        raise SystemExit("a resume needs --teacher-ckpt (see above)")
    teacher = (
        frozen_teacher(vae)
        if teacher_ckpt == args.ckpt
        else load_teacher(args.vae, teacher_ckpt, chunk=args.temporal_chunk, device=device)
    )  # before the hooks
    report = freeze_decoder_past_only(vae.decoder)
    set_temporal_chunk(vae, args.temporal_chunk)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    metrics_path = out / "metrics.jsonl"
    if log_path.exists() and not args.resume:
        raise FileExistsError(f"{log_path} exists; new run needs a new --out")
    log = log_path.open("a", encoding="utf-8")

    def say(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    params = [p for p in vae.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    say(
        json.dumps(
            {
                "config": asdict(cfg),
                "ckpt": args.ckpt,
                "freeze": report,
                "tokenizer": tok.describe(),
            }
        )
    )

    gate_frames = _load_clips(split["val"][: cfg.gate_clips], args.eval_frames, device)
    start_step = 0
    if args.resume:
        from .tok_train import load_checkpoint

        state = load_checkpoint(Path(args.resume), vae, optimizer)
        start_step = state["step"]
        say(f"resumed from {args.resume} at {start_step}")

    rng = np.random.default_rng(cfg.seed)
    sampler = ClipSampler(split, root_key="train", frames=cfg.window, seed=cfg.seed)
    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    milestones = set(cfg.milestones())

    for step in range(start_step, cfg.steps):
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            say(f"wall guard: stopping at step {step}")
            break
        clip_path, t0 = sampler.sample()
        frames, _offset = load_window(
            clip_path, cfg.window, 0, rng, device=device, t0=t0
        )
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr_at(step)
        stats = t35_step(vae, teacher, frames, schedule, cfg, optimizer, perceptual=perceptual)
        stats["step"] = step
        stats["lr"] = cfg.lr_at(step)
        if torch.cuda.is_available():
            stats["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(stats) + "\n")
        if step % cfg.log_every == 0 or step + 1 == cfg.steps:
            say(json.dumps(stats))

        if cfg.gate_every and step > 0 and step % cfg.gate_every == 0:
            vae.eval()
            gates = [static_gate(vae, f, schedule, perceptual=perceptual) for f in gate_frames]
            vae.train()
            summary = {
                key: sum(g[key] for g in gates) / len(gates)
                for key in gates[0]
            }
            with metrics_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"step": step, "static_gate": summary}) + "\n")
            say(json.dumps({"step": step, "static_gate": summary}))

        if step + 1 in milestones and not args.dry_run:
            path = out / f"ckpt_step{step + 1}.pth"
            save_checkpoint(path, vae, optimizer, step + 1, cfg, {"ckpt": args.ckpt})
            say(f"saved {path}")
        if args.dry_run:
            break

    log.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
