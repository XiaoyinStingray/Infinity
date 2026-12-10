#!/usr/bin/env python3
"""E2 training: one-step conditional suffix head on the on-policy cache.

Reads ``diffusion/e2_cache/<run>/<clip>/k<k_tx>/{codes.pt,unc.pt,meta.json}``
(written by ``tools/diff_ar_cache.py``) and trains ``wavear.diff.head.SuffixHead``
to map a noisy start point to the clean code-sum.

Per item (clip, k_tx, frame):

```text
c_tx  sum of the transmitted cells  (k < k_tx)          -- the decoder's ground truth
c_ar  sum of all AR-decoded cells                       -- the AR's answer (residual base)
c_gt  c_tx + sum of the GT suffix cells                 -- the target (training only)
conf  (p_argmax, margin) of the finest suffix cell       -- the AR's own confidence
base  c_ar for mode=residual, c_tx for mode=replace
```

Loss is a plain x0-prediction L1 on the latent (fast; the perceptual fine-tune is
a separate flag later).  Arms differ only in the conditioning:

```text
--arm pmax      conf = (p_argmax, margin)        A2
--arm entropy   conf = (entropy, margin)         A8 (negative control)
--arm blind     conf = 0                          A1
--arm random    conf = spatially shuffled pmax    A4 (same distribution, no alignment)
```

    python tools/diff_e2_train.py --cache .../e2_cache/r02 --steps 3000 \
        --arm pmax --mode residual --out .../e2_train/r02_pmax
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    p = argparse.ArgumentParser(description="E2 suffix-head training")
    p.add_argument("--cache", required=True)
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="pmax", choices=("pmax", "entropy", "blind", "random"))
    p.add_argument("--mode", default="residual", choices=("residual", "replace"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--sigma", default="0.2,0.9", help="noise level range sampled per step")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=0)
    return p.parse_args(argv)


def _to_finest(q_by_cell, sched, k_tx=None):
    """(1,32,h,w) code-sum of one frame, optionally dropping scales >= k_tx."""
    from wavear import tok_vae

    K = len(sched)
    q_list = [q_by_cell[(k, 0)] for k in range(K)]
    # sum_codes returns (B,d,1,h,w); the head works on (B,d,h,w)
    return tok_vae.sum_codes([q_list], sched, k_tx=k_tx).squeeze(2)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from torch import nn

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        print(f"[e2] gpu {args.gpu} -> {torch.cuda.get_device_name()}", flush=True)

    from wavear.diff.head import SuffixHead, corrupt

    cache = Path(args.cache)
    metas = sorted(cache.glob("*/*/meta.json"))
    if not metas:
        raise SystemExit(f"no cache under {cache}")
    print(f"[e2] {len(metas)} (clip,k_tx) entries, arm={args.arm} mode={args.mode}", flush=True)

    sig_lo, sig_hi = (float(x) for x in args.sigma.split(","))
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # ---- index: one item = (dir, frame) ----
    items = []
    sched = None
    for meta_path in metas:
        meta = json.loads(meta_path.read_text())
        if sched is None:
            from wavear.token import scale_schedule
            from wavear.grid import Grid, Scale
            from wavear.resolution import H_DIV_W_169, register_169, scales_for

            register_169()
            ladder = scales_for(meta.get("pn", "1M"), H_DIV_W_169)
            grid = Grid(
                scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
                frames=int(meta["frames"]),
            )
            sched = scale_schedule(grid)
        items.append((meta_path.parent, int(meta["k_tx"]), int(meta["frames"])))

    n_items = sum(f for _, _, f in items)
    print(f"[e2] {n_items} frame items", flush=True)

    K = len(sched)
    model = SuffixHead(width=args.width, blocks=args.blocks,
                       use_ar=args.mode == "residual").cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[e2] head {n_params/1e6:.2f} M params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = args.steps
    warm = min(200, total_steps // 10)
    import math

    def lr_lambda(step: int) -> float:
        warm_up = min(1.0, (step + 1) / max(warm, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / max(total_steps, 1)))
        return warm_up * max(0.05, cosine)

    sched_lr = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.jsonl"
    started = time.time()

    def prepare(dir_path: Path, k_tx: int, frame: int):
        blob = torch.load(dir_path / "codes.pt", map_location="cpu", weights_only=False)
        unc = torch.load(dir_path / "unc.pt", map_location="cpu", weights_only=False)
        q_ar = {c: t.float().cuda() for c, t in blob["q_ar"].items()}
        q_gt = {c: t.float().cuda() for c, t in blob["q_gt_suffix"].items()}
        # this loader is single-frame: shift every cell to t=0 for sum_codes
        q_ar0 = {(k, 0): q_ar[(k, frame)] for k in range(K)}
        q_gt0 = {(k, 0): q_gt[(k, frame)] for k in range(k_tx, K)}
        c_tx = _to_finest(q_ar0, sched, k_tx=k_tx)
        c_ar = _to_finest(q_ar0, sched)
        q_full = dict(q_ar0)
        q_full.update(q_gt0)
        c_gt = _to_finest(q_full, sched)
        cell = (K - 1, frame)
        u = unc[cell]
        pmax = u["p_argmax"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
        margin = u["margin"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
        if args.arm == "pmax":
            conf = torch.cat([pmax, margin], dim=1)
        elif args.arm == "entropy":
            ent = u["entropy"].reshape(1, 1, *c_tx.shape[-2:]).cuda()
            conf = torch.cat([ent, margin], dim=1)
        elif args.arm == "blind":
            conf = torch.zeros(1, 2, *c_tx.shape[-2:], device="cuda")
        else:  # random: same distribution, shuffled spatially
            idx = torch.randperm(pmax.shape[-1] * pmax.shape[-2])
            conf = torch.cat([pmax.reshape(1, 1, -1)[:, :, idx].reshape(pmax.shape),
                              margin], dim=1)
        return c_tx, c_ar, c_gt, conf

    # precompute once: (1,32,45,80) fp16 per frame is ~0.7 MB, 3400 frames ~2.4 GB
    print("[e2] precomputing frame tensors ...", flush=True)
    dataset = []
    for dir_path, k_tx, frames in items:
        # frame 0 is the I anchor: every cell is transmitted, so the cache has no
        # uncertainty for it and the head has nothing to do -> P frames only
        for f in range(1, frames):
            c_tx, c_ar, c_gt, conf = prepare(dir_path, k_tx, f)
            dataset.append((
                c_tx.half().cpu(), c_ar.half().cpu(), c_gt.half().cpu(), conf.half().cpu(),
            ))
    print(f"[e2] dataset {len(dataset)} frames", flush=True)

    for step in range(total_steps):
        idx = [rng.randrange(len(dataset)) for _ in range(args.batch)]
        c_tx = torch.cat([dataset[i][0] for i in idx]).cuda().float()
        c_ar = torch.cat([dataset[i][1] for i in idx]).cuda().float()
        c_gt = torch.cat([dataset[i][2] for i in idx]).cuda().float()
        conf = torch.cat([dataset[i][3] for i in idx]).cuda().float()
        base = c_ar if args.mode == "residual" else c_tx
        sigma = torch.empty(c_tx.shape[0], device="cuda").uniform_(sig_lo, sig_hi)
        x_t = corrupt(c_gt, base, sigma)
        x0, gate = model(x_t, sigma, base, c_tx, conf, c_ar=c_ar)
        out_lat = base + gate * (x0 - base)
        loss = (out_lat - c_gt).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched_lr.step()

        if step % args.log_every == 0 or step + 1 == total_steps:
            rec = {
                "step": step, "loss": float(loss), "grad_norm": float(gn),
                "gate_mean": float(gate.mean()), "sigma_mean": float(sigma.mean()),
                "lr": float(sched_lr.get_last_lr()[0]),
                "step_s": (time.time() - started) / (step + 1),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[e2] step {step:5d} loss {rec['loss']:.5f} gate {rec['gate_mean']:.3f} "
                  f"gn {rec['grad_norm']:.3f} {rec['step_s']:.2f}s/step", flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save({"model": model.state_dict(), "args": vars(args)},
                       out / f"ckpt_step{step+1}.pth")

    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "ckpt.pth")
    print(f"[e2] done in {(time.time()-started)/60:.1f} min -> {out/'ckpt.pth'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
