"""Matched-bpp table: ours (AC bytes) vs x265 interpolated at the same rate.

x265 points are the ones measured here (same 17 frames, same GT pixel path,
`wavear/check_hevc_gtsame.py`).  Interpolation is log-linear in bpp between the
two neighbouring CRF points.

    python tools/matched_bpp.py <ours_root> [<ours_root2> ...]
"""
from __future__ import annotations

import json
import math
import os
import sys

H, W, T = 720, 1280, 17

# (bpp, lpips, t_lpips) measured on the same clips/GT
X265 = {
    "Beauty": [
        (0.03431, 0.1539, 0.4143), (0.05592, 0.1404, 0.3930),
        (0.09877, 0.1159, 0.3230), (0.26166, 0.0769, 0.2106),
        (0.34596, 0.0653, 0.1767), (0.45131, 0.0548, 0.1443),
        (0.73434, 0.0372, 0.0955),
    ],
    "Bosphorus": [
        (0.04908, 0.2166, 0.2116), (0.09001, 0.1555, 0.1565),
        (0.16110, 0.1076, 0.1092),
    ],
    "HoneyBee": [
        (0.02482, 0.0631, 0.2862), (0.03708, 0.0452, 0.2779),
        (0.06030, 0.0331, 0.2627),
    ],
}


def interp(clip: str, bpp: float) -> tuple[float, float] | None:
    pts = sorted(X265.get(clip, []))
    if not pts or bpp < pts[0][0] or bpp > pts[-1][0]:
        return None
    for (b0, l0, t0), (b1, l1, t1) in zip(pts, pts[1:]):
        if b0 <= bpp <= b1:
            f = (math.log(bpp) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return l0 + f * (l1 - l0), t0 + f * (t1 - t0)
    return None


def ours(root: str) -> list[tuple]:
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        met = os.path.join(d, "metrics_eval.json")
        if not os.path.isfile(met):
            continue
        m = json.load(open(met))
        clip, _, k = name.rpartition("_k")
        bpp = m["bitstream_bytes"] * 8 / (H * W * T)
        out.append((clip, int(k), bpp, m["lpips"], m["t_lpips"], m))
    return out


def main() -> int:
    roots = sys.argv[1:]
    rows = []
    for r in roots:
        tag = os.path.basename(r.rstrip("/"))
        for clip, k, bpp, lp, tl, m in ours(r):
            x = interp(clip, bpp)
            rows.append((tag, clip, k, bpp, lp, tl, x))
    print("| run | clip | k | bpp (AC) | ours LPIPS | x265 @same bpp | ratio | ours t | x265 t |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag, clip, k, bpp, lp, tl, x in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
        if x is None:
            print(f"| {tag} | {clip} | {k} | {bpp:.5f} | {lp:.4f} | (out of x265 range) | — | {tl:.4f} | — |")
        else:
            print(f"| {tag} | {clip} | {k} | {bpp:.5f} | {lp:.4f} | {x[0]:.4f} | "
                  f"{lp / x[0]:.2f}x | {tl:.4f} | {x[1]:.4f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
