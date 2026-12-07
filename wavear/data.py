"""progvc720 data pipeline (on-the-fly for the probe; cache later).

Facts (verified on the cluster, 2026-12-07):

```text
/gdata1/zhaojy/datasets/progvc720/part_XXXX/<id>_<a>to<b>_w0.mp4
  1280x720, 16 fps, ~81 frames, h264, ~1.7 MB/clip
```

The image has no ``av``/``decord``/``imageio_ffmpeg``/``cv2``, so decoding goes
through the ffmpeg binary
(``/gdata1/zhaojy/tools/ffmpeg/ffmpeg``) as a rawvideo pipe.  The probe uses
T=33 on-the-fly; a pre-encoded cache is planned for the formal experiments.

Split policy (frozen before any result is seen, AGENTS §7.5):

* `train` / `val` are drawn once from the clip list with a fixed seed and
  written to a json; the file is never regenerated (``exist_ok=False``),
* `val` clips never train,
* the *test* set is UVG / HEVC-B (outside this module).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_FFMPEG = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"
HEIGHT, WIDTH, FPS = 720, 1280, 16


def natural_key(path: str):
    parts = re.split(r"(\d+)", os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def list_clips(root: str) -> list[str]:
    """Every ``*.mp4`` under ``root/part_*`` (sorted naturally)."""
    clips: list[str] = []
    for name in sorted(os.listdir(root), key=natural_key):
        part = os.path.join(root, name)
        if not os.path.isdir(part) or not name.startswith("part_"):
            continue
        clips.extend(
            os.path.join(part, f)
            for f in sorted(os.listdir(part), key=natural_key)
            if f.endswith(".mp4")
        )
    if not clips:
        raise FileNotFoundError(f"no clips under {root}/part_*")
    return clips


def freeze_split(
    clips: list[str],
    path: str,
    *,
    n_train: int = 5000,
    n_val: int = 200,
    seed: int = 0,
) -> dict:
    """Draw train/val once and write them; refuse to overwrite an existing file."""
    if n_train + n_val > len(clips):
        raise ValueError(f"asked {n_train}+{n_val} from {len(clips)} clips")
    if os.path.exists(path):
        raise FileExistsError(
            f"{path} already exists -- the split is frozen, do not redraw it (AGENTS §7.5)"
        )
    order = np.random.default_rng(seed).permutation(len(clips))
    train = [clips[i] for i in order[:n_train]]
    val = [clips[i] for i in order[n_train : n_train + n_val]]
    payload = {
        "seed": seed,
        "source": "progvc720",
        "clips_total": len(clips),
        "n_train": n_train,
        "n_val": n_val,
        "resolution": [HEIGHT, WIDTH],
        "fps": FPS,
        "train": train,
        "val": val,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=0)
    return payload


def load_split(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def decode_clip(
    path: str,
    frames: int,
    start: int = 0,
    *,
    ffmpeg: str = DEFAULT_FFMPEG,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> torch.Tensor:
    """Decode ``frames`` from ``start`` as ``(T, 3, H, W)`` uint8.

    Decodes the whole clip and slices, because the probe's clips are only 81
    frames (~224 MB raw) and per-step seeks would cost more than the copy.
    """
    if frames < 1 or start < 0:
        raise ValueError(f"bad window frames={frames} start={start}")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-vf", f"scale={width}:{height}:flags=bicubic",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = height * width * 3
    available = len(raw) // frame_bytes
    if available < start + frames:
        raise ValueError(
            f"{path}: needed {start + frames} frames, decoded {available} "
            f"({len(raw)} bytes)"
        )
    buffer = np.frombuffer(raw, dtype=np.uint8, count=available * frame_bytes)
    buffer = buffer.reshape(available, height, width, 3)[start : start + frames]
    return torch.from_numpy(buffer.copy()).permute(0, 3, 1, 2).contiguous()


def frames_to_float(frames: torch.Tensor, device="cuda") -> torch.Tensor:
    """``(T,3,H,W)`` uint8 -> ``(1,T,3,H,W)`` float in ``[-1, 1]``."""
    return (frames.to(device).float() / 127.5 - 1.0).unsqueeze(0)


@dataclass
class ClipSampler:
    """Random clip + random 33-frame window from a frozen split."""

    split: dict
    root_key: str = "train"
    frames: int = 33
    seed: int = 0

    def __post_init__(self) -> None:
        self.clips = list(self.split[self.root_key])
        if not self.clips:
            raise ValueError(f"split has no {self.root_key} clips")
        self.rng = np.random.default_rng(self.seed)
        self.clip_frames = int(self.split.get("clip_frames", 81))

    def sample(self) -> tuple[str, int]:
        clip = self.clips[int(self.rng.integers(len(self.clips)))]
        hi = max(self.clip_frames - self.frames, 0)
        start = int(self.rng.integers(hi + 1)) if hi else 0
        return clip, start
