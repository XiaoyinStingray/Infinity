"""Does the fitted copy prior *transfer*?  Fit on one clip set, measure CE on another.

This is the number that decides r04's rate case, and it is not the in-sample fit:

* ``CE(fit)``  in-sample, always optimistic (the gate can memorise this clip's
  per-token difficulty; 0.006 bits/bit is not a forecast),
* ``CE(xfer)`` fit on A, evaluated on B -- the only honest forecast,
* ``H(marg)``  what "copy with one global confidence" would cost (the marginal
  entropy).  The gap between ``CE(xfer)`` and ``H(marg)`` is the *value of the
  per-token gate*, i.e. of ``m_t``.

The direction matters: fitting on **moving** content and evaluating on **static**
content is the real deployment (val is mixed YouTube, the gate clip is HoneyBee).
The reverse direction shows what happens when the calibration set is too static.

    python tools/check_prior_transfer.py \
        --fit $EXP/ar/v1_720p_r04/p0_probe/stats.pt \
        --eval $EXP/ar/v1_720p_r04/p0_probe/from_cells_uvg/stats.pt \
        --name-fit val --name-eval uvg
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavear.prior import fit_gain_ce, fit_logistic_1d, ref_magnitude  # noqa: E402


def ce_bits_per_bit(m, hit, a, b, s0, mag) -> float:
    w = torch.sigmoid(a + b * torch.log1p(m))
    z = 2.0 * mag * w * (2.0 * hit - 1.0)
    if s0 <= 0:
        return 1.0
    return float(-torch.log2(torch.sigmoid(s0 * z).clamp_min(1e-12)).mean())


def entropy(acc: float) -> float:
    if not 0.0 < acc < 1.0:
        return 0.0
    return -(acc * math.log2(acc) + (1 - acc) * math.log2(1 - acc))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="copy-prior transfer check")
    parser.add_argument("--fit", required=True, help="stats.pt to calibrate on")
    parser.add_argument("--eval", required=True, help="stats.pt to measure on")
    parser.add_argument("--name-fit", default="fit")
    parser.add_argument("--name-eval", default="eval")
    parser.add_argument("--d-bits", type=int, default=32)
    parser.add_argument("--r03-bpp", type=float, default=None,
                        help="r03 rate_bpp_ideal at the same clip/k_tx, for the delta")
    args = parser.parse_args(argv)

    mag = ref_magnitude(args.d_bits)
    fit = torch.load(args.fit, map_location="cpu")
    ev = torch.load(args.eval, map_location="cpu")
    common = sorted(set(fit) & set(ev))
    if not common:
        raise SystemExit("the two stats files share no scale")

    print(f"fit on {args.name_fit} -> evaluate on {args.name_eval}")
    print("  k  acc(fit) acc(eval) | CE fit  CE xfer  H marg | b       s0")
    tot_ce = tot_h = tot_n = 0.0
    for k in common:
        pf, pe = fit[k].float(), ev[k].float()
        mf, hf = pf[:, 0], pf[:, 1]
        me, he = pe[:, 0], pe[:, 1]
        a, b = fit_logistic_1d(torch.log1p(mf), hf, iters=400, lr=0.5)
        s0 = fit_gain_ce(mf, hf, a, b, mag)
        acc_e = float(he.mean())
        ce_fit = ce_bits_per_bit(mf, hf, a, b, s0, mag)
        ce_x = ce_bits_per_bit(me, he, a, b, s0, mag)
        H = entropy(acc_e)
        n = me.numel()
        tot_ce += ce_x * n
        tot_h += H * n
        tot_n += n
        print(
            f"{k:3d}  {float(hf.mean()):7.4f} {acc_e:9.4f} | {ce_fit:6.3f} {ce_x:8.3f} {H:7.3f} | "
            f"{b:+.3f} {s0:6.2f}"
        )
    ce, hm = tot_ce / tot_n, tot_h / tot_n
    print(f"all                    |        {ce:8.3f} {hm:7.3f}")
    print()
    print(f"P-region bits/bit: xfer={ce:.3f}  marginal-copy={hm:.3f}  "
          f"gate value={(1 - ce / hm) * 100 if hm else 0:.0f}% of the marginal cost")
    if args.r03_bpp:
        print(
            f"r03 rate_bpp_ideal={args.r03_bpp:.5f}; a P-region cost of {ce:.3f} bits/bit "
            f"maps to roughly {args.r03_bpp * (0.35 + 0.65 * ce / 0.75):.5f} bpp if the "
            "I frame keeps its share -- use the eval's own numbers, this is a sanity bound"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
