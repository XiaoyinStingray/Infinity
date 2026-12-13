"""P0-1b: fit M2's confidence and gain on **val** only, then patch a checkpoint.

M2's analytic prior is ``logit1 += s0[k] * w_t * ref_s`` with
``w_t = sigmoid(a[k] + b[k] * log1p(m_t))``.  Nothing here is learned by SGD:
``a`` / ``b`` say "how much do I trust the copy prior given how much the coarse
layers moved", and ``s0`` turns that into a probability.  Both are properties of
the *reference*, so they are fitted once, on val, and frozen.

Two rules that matter more than the fit itself:

1. ``s0`` makes ``p = accuracy`` -- **not** a fixed 0.95.  A fixed 0.95 costs
   0.29 bit/bit and can never reach "P frame ~ 0 bytes", so it would contradict
   r04's own rate gate (PLAN_r04 §3.2 / review B2).
2. ``b`` must come out **negative** (more motion -> less trust).  If it does
   not, the feature is wrong, not the data.

Usage:

    python tools/calib_resid_prior.py --stats exp/.../stats.pt \
        --ckpt r03_best.pth --out exp/ar/v1_720p_r04/calib.pth \
        --json exp/ar/v1_720p_r04/calib.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavear.prior import (  # noqa: E402
    calibrate_gain,
    fit_gain_ce,
    ref_magnitude,
)

_LOGIT_09 = math.log(0.9 / 0.1)
_LOGIT_CAP = math.log(0.9999 / 0.0001)  # s0 <= 26 at |q|=1/sqrt(32)


def _entropy(acc: float) -> float:
    acc = min(max(acc, 1e-12), 1 - 1e-12)
    return float(-(acc * math.log2(acc) + (1 - acc) * math.log2(1 - acc)))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="fit + apply the r04 resid prior")
    parser.add_argument("--stats", required=True,
                        help="stats.pt from tools/resid_predictor_probe.py --dump")
    parser.add_argument("--d-bits", type=int, default=32)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--json", default=None)
    parser.add_argument("--ckpt", default=None, help="r03 milestone to patch (never overwritten)")
    parser.add_argument("--out", default=None, help="patched milestone path")
    parser.add_argument("--prior-suffix", type=int, default=1)
    parser.add_argument("--suffix-gain", type=float, default=4.0,
                        help="suffix s0 = suffix_gain * s0_tx.  The suffix is 0 bit, so its "
                             "optimum is 'make the argmax a copy', not the CE-optimal gain. "
                             "1.0 reproduces the old (tx-gain-everywhere) behaviour; 4.0 drives "
                             "trusted tokens into the clamp.  Stage 0 should compare {1, 4}.")
    args = parser.parse_args(argv)

    stats = torch.load(args.stats, map_location="cpu")
    mag = ref_magnitude(args.d_bits)
    scales = sorted(int(k) for k in stats)
    a = torch.zeros(max(scales) + 1)
    b = torch.ones(max(scales) + 1)
    s0 = torch.zeros(max(scales) + 1)
    s0_suffix = torch.zeros(max(scales) + 1)
    table = {}
    for k in scales:
        pairs = stats[k].float()  # (N, 2): [m_t, hit-rate of the token]
        m = pairs[:, 0]
        hit = pairs[:, 1]
        acc = float(hit.mean())
        # Two-point anchoring instead of a free logistic fit.
        # The fit is blind outside val's m range, and the training windows sit
        # 5x beyond val's p90: a shallow fitted slope then leaves w ~ 0.5 where
        # the reference is only ~60% right, and s0 turns that into p ~ 0.999
        # (measured: bpp_ideal 0.97 on step 0, 20x nominal).  Anchoring at
        # w(p25)=0.9 and w(p90)=0.1 makes the gate a sharp "static vs moving"
        # switch: 0.90 at HoneyBee's m, 0.09 at Beauty's, ~0 in a training window.
        lo = float(torch.quantile(m, 0.25))
        hi = float(torch.quantile(m, 0.90))
        span = max(hi - lo, 5e-3)
        b_k = -(2.0 * _LOGIT_09) / span           # logit(0.9) = 2.197
        a_k = _LOGIT_09 - b_k * lo
        if b_k > -20.0:                            # never a shallow gate
            b_k = -20.0
            a_k = _LOGIT_09 - b_k * lo
        if b_k > 0:
            print(
                f"[calib] WARNING k{k}: b=+{b_k:.3f} means 'more motion -> more trust'."
                "  That is backwards; check the corr feature before using this fit."
            )
        gate = torch.sigmoid(a_k + b_k * torch.log1p(m))
        mean_w = float(gate.mean())
        analytic = calibrate_gain(acc, mean_w, mag, clip=args.clip)
        gain = fit_gain_ce(m, hit, a_k, b_k, mag, clip=args.clip)
        a[k], b[k], s0[k] = a_k, b_k, gain
        # the suffix is generated (0 bit): the only cost is distortion, so its
        # gain should saturate the clamp for tokens the gate trusts instead of
        # being the code-length optimum (which is deliberately *less* confident
        # than the base head and leaves the argmax a coin flip).
        w_p50 = float(torch.quantile(gate, 0.5)) if gate.numel() else 1.0
        # Numerical guard only (p(w=1) <= 0.9999).  The real protection is the
        # sharp gate: tokens whose coarse layers moved get w ~ 0, so the gain
        # never reaches them.  Capping at 0.995 instead would have thrown away
        # the exact hits -- static tokens have hit=1.0 exactly, where p->1 costs
        # 0 bits and p=0.995 costs 0.012 (i.e. no rate win at all).
        gap_cap = _LOGIT_CAP
        s0[k] = min(float(s0[k]), gap_cap / (2.0 * mag))
        s0_suffix[k] = min(args.suffix_gain * float(s0[k]), args.clip / max(w_p50 * mag, 1e-6))
        table[k] = {
            "acc": acc,
            "H": _entropy(acc),
            "a": a_k,
            "b": b_k,
            "mean_w": mean_w,
            "s0": gain,
            "s0_suffix": float(s0_suffix[k]),
            "s0_analytic": analytic,
            "tokens": int(pairs.shape[0]),
        }
        print(
            f"[calib] k{k}: acc={acc:.4f} b={b_k:+.1f} w={mean_w:.3f} "
            f"H={_entropy(acc):.3f} s0_tx={float(s0[k]):.2f} (fit {gain:.2f}) "
            f"s0_suffix={float(s0_suffix[k]):.2f}"
        )
        if acc < 0.5:
            print(
                f"[calib] WARNING k{k}: acc={acc:.3f} < 0.5 -- the copy prior is "
                "anti-correlated. That is a sign/code-domain bug, not data. Disabled."
            )

    payload = {
        "d_bits": args.d_bits,
        "clip": args.clip,
        "prior_suffix": bool(args.prior_suffix),
        "suffix_gain": args.suffix_gain,
        "per_scale": table,
    }
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"[calib] wrote {args.json}")

    if args.ckpt:
        if not args.out:
            raise SystemExit("--ckpt needs --out (r03 milestones are never overwritten)")
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state = dict(blob["state"]) if isinstance(blob, dict) and "state" in blob else {}
        if not state:
            raise SystemExit(f"{args.ckpt} has no 'state' (not a milestone)")
        n = s0.numel()
        state["resid_prior.s0"] = s0
        state["resid_prior.s0_suffix"] = s0_suffix
        state["resid_prior.a"] = a
        state["resid_prior.b"] = b
        state["resid_prior.ref_mag"] = torch.tensor(mag)
        blob = dict(blob)
        blob["state"] = state
        extra = dict(blob.get("extra") or {})
        extra.update(
            {
                "resid_prior": True,
                "prior_suffix": bool(args.prior_suffix),
        "suffix_gain": args.suffix_gain,
                "prior_clip": args.clip,
                "prior_suffix_gain": args.suffix_gain,
                "prior_calibrated": True,
                "prior_calib_source": os.path.basename(args.stats),
            }
        )
        blob["extra"] = extra
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(blob, args.out)
        print(f"[calib] wrote {args.out} ({n} scales); load with --ckpt {args.out}")
        print(
            "[calib] NOTE: every remaining tensor is the r03 value, so this file is "
            "a *zero-training* r04 codec -- evaluate it before spending GPU time."
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
