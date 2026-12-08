#!/usr/bin/env python3
"""D0: VAE-only rate ladder on the **test** sets (HEVC-B / UVG).

Same measurement as ``tools/tok_t1_ladder.py`` (``wavear/tok_ladder.py``), but
on the frozen test protocol of this project:

```text
1080p YUV420 -> fps=16 -> 1280x720 -> 33 frames
```

What it answers (PLAN E0/E1): for every ``k_tx``, how much perceptual error
remains when the fine scales carry **no information at all**, and therefore
what the *maximum* gain of any 0-bit suffix generator can be:

```text
headroom(k_tx) = lpips(zero suffix @ k_tx) - lpips(full code-sum)
```

``lpips(full)`` is also the frozen-VAE ceiling (H5): no refiner can go below
it.  **No AR and no entropy coder are involved** — this is a
``[diagnostic]`` upper bound, never a codec R-D point.

Usage:
    python tools/diff_vae_ladder.py --test-root /gdata1/zhaojy/datasets/test \
        --max-clips 6 --frames 33 --k-tx 1,3,5,7,9,11,13 --lpips --dists \
        --out exp/diffusion/e0_headroom/r01/ladder.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

DEFAULT_VAE = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="D0 test-set VAE ladder")
    parser.add_argument("--vae", default=DEFAULT_VAE)
    parser.add_argument("--test-root", default="/gdata1/zhaojy/datasets/test")
    parser.add_argument("--sets", default="hevc_b,uvg")
    parser.add_argument("--max-clips", type=int, default=6,
                        help="per set; 0 = all clips")
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--k-tx", default="1,3,5,7,9,11,13")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--dists", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--ffmpeg", default="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
    return parser.parse_args(argv)


def _headroom(agg: dict[str, dict], ceiling: str = "13") -> dict[str, float | None]:
    """``lpips(k_tx) - lpips(ceiling)``: the 0-bit refiner's maximum gain."""
    if ceiling not in agg:
        return {}
    top = agg[ceiling].get("lpips")
    if top is None:
        return {}
    return {
        k: (None if row.get("lpips") is None else row["lpips"] - top)
        for k, row in agg.items()
    }


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.diff.testset import collect, decode_clip
    from wavear.tok_ladder import aggregate_ladder, check_k_txs, ladder_for_clip
    from wavear.tok_metrics import Dists, Perceptual
    from wavear.tok_vae import load_vae_2d, schedule_169, to_bcthw
    from wavear.data import frames_to_float

    sets = tuple(part for part in args.sets.split(",") if part.strip())
    clips = collect(args.test_root, sets, max_clips=args.max_clips)
    if not clips:
        raise SystemExit(f"no test clips under {args.test_root}")

    schedule = schedule_169()
    k_txs = check_k_txs(
        [int(x) for x in args.k_tx.split(",") if x.strip()], len(schedule)
    )
    if len(schedule) not in k_txs:
        k_txs = tuple(sorted({*k_txs, len(schedule)}))

    vae, report = load_vae_2d(args.vae, test_mode=True)
    if not report.ok:
        raise SystemExit(json.dumps(report.as_dict()))
    vae.to(args.device).eval()
    perceptual = Perceptual(device=args.device) if args.lpips else None
    dists = Dists(device=args.device) if args.dists else None

    rows = []
    rows_by_set: dict[str, list] = {name: [] for name in sets}
    per_clip = []
    for index, clip in enumerate(clips):
        raw = decode_clip(
            clip.path,
            args.frames,
            fps=args.fps,
            source_fps=clip.source_fps,
            source_height=clip.source_height,
            source_width=clip.source_width,
            ffmpeg=args.ffmpeg,
        )
        frames = to_bcthw(frames_to_float(raw, device=args.device))
        clip_rows = ladder_for_clip(
            vae,
            frames,
            schedule,
            k_txs,
            temporal=False,
            perceptual=perceptual,
            dists=dists,
        )
        rows.extend(clip_rows)
        rows_by_set[clip.set_name].extend(clip_rows)
        per_clip.append(
            {
                **clip.as_dict(),
                "frames": args.frames,
                "fps": args.fps,
                "ladder": [row.as_dict() for row in clip_rows],
            }
        )
        print(
            f"[{index + 1}/{len(clips)}] {clip.set_name}/{clip.name} "
            f"src={clip.source_fps:g}fps {clip.source_width}x{clip.source_height}",
            flush=True,
        )

    by_set = {}
    for set_name in sets:
        set_rows = rows_by_set[set_name]
        if set_rows:
            by_set[set_name] = aggregate_ladder(set_rows)
    overall = aggregate_ladder(rows)

    payload = {
        "gate": "E0-headroom",
        "tag": "diagnostic",  # zero suffix uses no AR; never a codec point
        "vae": args.vae,
        "test_root": args.test_root,
        "sets": list(sets),
        "clips": len(clips),
        "frames": args.frames,
        "fps": args.fps,
        "protocol": "1080p YUV420 -> fps=16 -> 1280x720",
        "k_txs": list(k_txs),
        "lpips": bool(args.lpips),
        "dists": bool(args.dists),
        "by_set": by_set,
        "overall": overall,
        "headroom_lpips_overall": _headroom(overall, str(len(schedule))),
        "per_clip": per_clip,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv:
        _write_csv(Path(args.csv), by_set, overall)
    print(json.dumps({"overall": overall,
                      "headroom": payload["headroom_lpips_overall"]}, indent=2))
    return 0


def _write_csv(path: Path, by_set: dict, overall: dict) -> None:
    fields = [
        "set", "k_tx", "clips", "nominal_bits_per_pixel", "lpips", "dists",
        "psnr", "t_lpips",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for set_name, agg in [*by_set.items(), ("overall", overall)]:
            for row in agg.values():
                writer.writerow({"set": set_name, **{k: row.get(k) for k in fields if k != "set"}})


if __name__ == "__main__":
    raise SystemExit(main())
