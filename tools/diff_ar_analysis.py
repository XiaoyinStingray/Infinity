#!/usr/bin/env python3
"""E1 analysis: AR failure profile from the extraction dump (CPU only).

Reads ``exp/diffusion/e1_arprofile/<run>/<set>/<clip>/{codes_gt.pt,k*/*.pt}``
written by ``tools/diff_ar_extract.py`` and answers the E1 questions:

1. **Where** does the AR lose?  Per-scale relative latent residual
   ``||q_ar - q_gt|| / ||q_gt||`` on the suffix cells.
2. **Does it drift?**  The same residual as a function of frame index.
3. **Is the AR uncertainty informative?**  Per-token entropy vs per-token
   residual: Spearman rho, AUROC of "high residual" from entropy, and the
   2x2 table of PLAN §2.2 (uncertainty x residual).
4. **How far is AR from the bracket?**  ``zero_suffix`` / ``ar`` / ``ceiling``
   per k_tx, aggregated per set.

Everything here is ``[diagnostic]``: it uses the encoder's GT ``q`` as a
reference.  No number from this file is a codec result.

    python tools/diff_ar_analysis.py --root exp/diffusion/e1_arprofile/r01 \
        --out exp/diffusion/e1_arprofile/r01/analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

CELL = tuple  # (k, t)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="E1 AR failure profile")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--suffix-only", action="store_true", default=True)
    return parser.parse_args(argv)


def load_tensor_dict(path: Path, key: str = "q"):
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    if key not in blob:
        raise KeyError(f"{path} has no {key!r}; got {sorted(blob)}")
    return blob[key]


def _rankdata(values):
    """Average ranks (no scipy)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def spearman(x, y) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _rankdata(x), _rankdata(y)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def auroc(scores, labels) -> float | None:
    """P(score_pos > score_neg) with ties counted 0.5; O(n log n) via sorting."""
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    positives = sum(1 for _, label in pairs if label)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        rank_sum += average_rank * sum(1 for k in range(i, j + 1) if pairs[k][1])
        i = j + 1
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0


def relative_residual(q_ar, q_gt):
    import torch

    diff = (q_ar.float() - q_gt.float()).pow(2).sum(dim=1).sqrt().reshape(-1)
    norm = q_gt.float().pow(2).sum(dim=1).sqrt().reshape(-1).clamp_min(1e-8)
    return (diff / norm).tolist()


def token_residual(q_ar, q_gt):
    import torch

    return (q_ar.float() - q_gt.float()).pow(2).sum(dim=1).sqrt().reshape(-1)


def find_runs(root: Path):
    """Every ``<set>/<clip>/k<k_tx>`` with the three artefacts."""
    out = []
    for metrics_path in sorted(root.glob("*/*/k*/metrics.json")):
        run_dir = metrics_path.parent
        clip_dir = run_dir.parent
        if not (clip_dir / "codes_gt.pt").exists():
            continue
        if not (run_dir / "cells.pt").exists():
            continue
        out.append((clip_dir, run_dir, json.loads(metrics_path.read_text())))
    return out


def main(argv=None) -> int:
    args = get_args(argv)
    root = Path(args.root)
    runs = find_runs(root)
    if not runs:
        raise SystemExit(f"no runs under {root} (need <set>/<clip>/k<k>/metrics.json)")

    rows = []
    residual_by_scale = defaultdict(list)
    residual_by_frame = defaultdict(list)
    entropy_all: list[float] = []
    residual_all: list[float] = []
    calibration_by_cell_type = defaultdict(lambda: {"entropy": [], "residual": []})
    for clip_dir, run_dir, metrics in runs:
        q_gt = load_tensor_dict(clip_dir / "codes_gt.pt")
        q_ar = load_tensor_dict(run_dir / "cells.pt")
        uncertainty = None
        unc_path = run_dir / "uncertainty.pt"
        if unc_path.exists():
            import torch

            uncertainty = torch.load(unc_path, map_location="cpu", weights_only=False)
        k_tx = int(metrics["k_tx"])
        for cell, q in q_ar.items():
            k, t = cell
            if k < k_tx:
                continue  # transmitted: the error is zero by definition
            rel = relative_residual(q, q_gt[cell])
            residual_by_scale[k].extend(rel)
            residual_by_frame[t].extend(rel)
            if uncertainty and cell in uncertainty:
                residual = token_residual(q, q_gt[cell])
                entropy = uncertainty[cell]["entropy"].reshape(-1)
                n = min(len(entropy), len(residual))
                entropy_all.extend(entropy[:n].tolist())
                residual_all.extend(residual[:n].tolist())
                # per-scale bucket, keeps the 2x2 honest across scales
                bucket = "fine" if k >= (q_gt[cell].shape[-2] and k_tx + 3) else "suffix"
                calibration_by_cell_type[bucket]["entropy"].extend(entropy[:n].tolist())
                calibration_by_cell_type[bucket]["residual"].extend(residual[:n].tolist())
        rows.append(
            {
                "set": metrics.get("set"),
                "clip": metrics.get("clip"),
                "k_tx": k_tx,
                "ar": metrics["ar"],
                "zero_suffix": metrics["zero_suffix"],
                "ceiling": metrics["ceiling"],
                "nominal_bpp": metrics["stats"]["nominal_bpp"],
                "rate_bpp_ideal": metrics["stats"]["rate_bpp_ideal"],
                "bitstream_bytes": metrics["stats"]["bitstream_bytes"],
            }
        )

    def summarize(rows_subset):
        if not rows_subset:
            return {}
        out = {}
        for key in ("lpips", "dists", "t_lpips", "psnr"):
            for arm in ("ar", "zero_suffix", "ceiling"):
                values = [
                    r[arm][key] for r in rows_subset if r[arm].get(key) is not None
                ]
                if values:
                    out[f"{arm}_{key}"] = sum(values) / len(values)
        out["nominal_bpp"] = sum(r["nominal_bpp"] for r in rows_subset) / len(rows_subset)
        out["rate_bpp_ideal"] = sum(r["rate_bpp_ideal"] for r in rows_subset) / len(rows_subset)
        out["clips"] = len(rows_subset)
        return out

    by_k_tx = {}
    for k_tx in sorted({r["k_tx"] for r in rows}):
        by_k_tx[str(k_tx)] = summarize([r for r in rows if r["k_tx"] == k_tx])
    by_set_k = {}
    for set_name in sorted({r["set"] for r in rows if r["set"]}):
        for k_tx in sorted({r["k_tx"] for r in rows}):
            subset = [r for r in rows if r["set"] == set_name and r["k_tx"] == k_tx]
            if subset:
                by_set_k[f"{set_name}/k{k_tx}"] = summarize(subset)

    # 2x2 of PLAN §2.2 on the suffix tokens
    two_by_two = {}
    rho = None
    auc = None
    if entropy_all:
        rho = spearman(entropy_all, residual_all)
        threshold = median(residual_all)
        labels = [1 if r > threshold else 0 for r in residual_all]
        auc = auroc(entropy_all, labels)
        e_mid = median(entropy_all)
        for name, lo_hi in (
            ("lo_unc_lo_res", (0, 0)),
            ("lo_unc_hi_res", (0, 1)),
            ("hi_unc_lo_res", (1, 0)),
            ("hi_unc_hi_res", (1, 1)),
        ):
            hi_e, hi_r = lo_hi
            two_by_two[name] = sum(
                1
                for e, r in zip(entropy_all, residual_all)
                if (e > e_mid) == bool(hi_e) and (r > threshold) == bool(hi_r)
            )
        two_by_two["total"] = len(entropy_all)
        two_by_two["entropy_median"] = e_mid
        two_by_two["residual_median"] = threshold

    def curve(bucket):
        return {str(k): sum(v) / len(v) for k, v in sorted(bucket.items()) if v}

    payload = {
        "tag": "diagnostic",
        "root": str(root),
        "rows": rows,
        "by_k_tx": by_k_tx,
        "by_set_k_tx": by_set_k,
        "residual_rel_by_scale": curve(residual_by_scale),
        "residual_rel_by_frame": curve(residual_by_frame),
        "uncertainty": {
            "tokens": len(entropy_all),
            "spearman_entropy_vs_residual": rho,
            "auroc_entropy_predicts_high_residual": auc,
            "two_by_two": two_by_two,
            "by_bucket": {
                name: {
                    "tokens": len(v["entropy"]),
                    "spearman": spearman(v["entropy"], v["residual"]),
                }
                for name, v in calibration_by_cell_type.items()
            },
        },
    }

    out_path = Path(args.out) if args.out else root / "analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'k_tx':>4} {'clips':>5} {'bpp':>7} {'zero':>7} {'AR':>7} {'ceil':>7} "
          f"{'dists_ar':>9} {'t-lpips_ar':>11}")
    for k_tx, row in payload["by_k_tx"].items():
        print(
            f"{k_tx:>4} {row['clips']:>5} {row['nominal_bpp']:>7.4f} "
            f"{row['zero_suffix_lpips']:>7.4f} {row['ar_lpips']:>7.4f} "
            f"{row['ceiling_lpips']:>7.4f} {row['ar_dists']:>9.4f} {row['ar_t_lpips']:>11.4f}"
        )
    print(f"\nresidual by scale : {payload['residual_rel_by_scale']}")
    print(f"residual by frame  : {payload['residual_rel_by_frame']}")
    print(f"uncertainty        : rho={rho} auc={auc} 2x2={two_by_two}")
    print(f"\nwritten: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
