#!/usr/bin/env python3
"""progvc720 provenance guard: split checksum, 720p probe, test overlap.

T0/T2/T3 all read progvc720.  Before any result is used, this tool must show:

* the split file hash + canonical content hash (frozen, not redrawn);
* sampled clips really are 1280x720 / 16 fps (no silent resize);
* the clip list has no intersection with UVG / HEVC-B (test leakage).

If ``--test-list`` is absent it records ``overlap: not_checked`` and exits 0
(the lists are still 待确认 in DATA.md); if an intersection is found it exits 2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".yuv", ".avi", ".mov")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--probe", type=int, default=8, help="clips to probe per split")
    p.add_argument("--test-list", default=None, help="file of paths, or a directory")
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--out", default="exp/tok_data/data_check.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = get_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from wavear.data import DEFAULT_FFMPEG, load_split, probe_video, sha256_file, split_checksum

    split_path = Path(args.split)
    if not split_path.exists():
        raise SystemExit(
            f"{split_path} does not exist.  The split is frozen by the owner/AR "
            "group (DATA.md §3); do not redraw it here."
        )
    split = load_split(str(split_path))
    ffmpeg = args.ffmpeg or DEFAULT_FFMPEG

    payload: dict[str, object] = {
        "gate": "data",
        "split": str(split_path),
        "split_sha256": sha256_file(str(split_path)),
        "split_content_sha256": split_checksum(split),
        "clips_total": split.get("clips_total"),
        "n_train": len(split.get("train", [])),
        "n_val": len(split.get("val", [])),
        "seed": split.get("seed"),
    }
    ok = True

    probes = []
    seen = set()
    for key in ("train", "val"):
        for clip in list(split.get(key, []))[: args.probe]:
            if not os.path.exists(clip):
                probes.append({"path": clip, "error": "missing"})
                ok = False
                continue
            info = probe_video(clip, ffmpeg=ffmpeg)
            probes.append({"path": clip, **info})
            seen.add((info["width"], info["height"], info["fps"]))
            if (info["width"], info["height"]) != (1280, 720) or (
                info["fps"] is not None and abs(info["fps"] - 16.0) > 0.5
            ):
                ok = False
    payload["probes"] = probes
    payload["probe_ok"] = ok
    payload["observed_formats"] = sorted({str(x) for x in seen})

    overlap = _overlap(split, args.test_list)
    payload.update(overlap)
    if overlap.get("overlap_count", 0):
        ok = False
    payload["ok"] = bool(ok)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "probes"}, indent=2))
    if not ok:
        return 2 if overlap.get("overlap_count", 0) else 1
    return 0


def _overlap(split: dict, test_list: str | None) -> dict:
    if not test_list:
        return {"overlap": "not_checked", "overlap_count": 0}
    root = Path(test_list)
    if not root.exists():
        return {"overlap": f"test-list missing: {test_list}", "overlap_count": 0}
    if root.is_dir():
        files = [
            str(p) for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS
        ]
    else:
        files = [
            line.strip()
            for line in root.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    prog = [str(p) for key in ("train", "val") for p in split.get(key, [])]

    def key(path: str) -> str:
        name = os.path.basename(path)
        return os.path.splitext(name)[0]

    prog_keys = {key(p) for p in prog}
    test_keys = {key(p) for p in files}
    inter = sorted(prog_keys & test_keys)
    return {
        "test_list": test_list,
        "test_clips": len(files),
        "overlap_count": len(inter),
        "overlap_examples": inter[:5],
        "overlap": "clean" if not inter else "LEAK",
    }


if __name__ == "__main__":
    raise SystemExit(main())
