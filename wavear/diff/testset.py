"""Test-set reader for the diffusion group (HEVC-B / UVG raw YUV).

The v1 codec is **1280x720 / 16 fps** (``docs/DATA.md`` §2).  The test sets are
1920x1080 YUV420 at 24-120 fps, so they have to be converted before they can
share a table with ``progvc720`` val: scaling alone would leave the temporal
statistics (and therefore t-LPIPS) incomparable.

Protocol used here (recorded per clip in ``meta.json``):

```text
source 1080p YUV420  --ffmpeg-->  fps=16  -->  scale=1280:720  -->  rgb24
```

``fps=16`` runs *before* the scale filter so ffmpeg decimates at full source
resolution (nearest-frame selection, no interpolation); this keeps the same
2.06 s window for every source frame rate at ``frames=33``.

Colour conversion is ffmpeg's, i.e. exactly the path the tokenizer / AR already
use (``wavear.data.decode_clip``), so LPIPS stays comparable with their numbers.

This module deliberately does **not** touch ``wavear/data.py`` (AR / Tokenizer
owned); it only re-implements the rawvideo input plumbing the test sets need.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_FFMPEG = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"

#: v1 protocol (docs/DATA.md §2): 720p / 16 fps, 33-frame clip.
FPS = 16
HEIGHT = 720
WIDTH = 1280

#: test sub-directories under ``--test-root``; HEVC-B and UVG only
#: (MCL-JCV is paused, AGENTS §7.6).
SETS: dict[str, str] = {"hevc_b": "HEVC/B", "uvg": "UVG"}

_SIZE_RE = re.compile(r"(\d{3,4})x(\d{3,4})")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)fps")


@dataclass(frozen=True)
class ClipSpec:
    """One test sequence plus the metadata needed to decode it."""

    name: str
    path: str
    source_fps: float
    source_height: int
    source_width: int
    set_name: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "path": self.path,
            "source_fps": self.source_fps,
            "source_height": self.source_height,
            "source_width": self.source_width,
            "set": self.set_name,
        }


def parse_fps(name: str) -> float:
    """``Beauty_1920x1080_120fps_420_8bit_YUV.yuv`` -> ``120.0``.

    Raises when the frame rate is not in the name: guessing it would silently
    change the resampling and the temporal metrics.
    """
    match = _FPS_RE.search(name)
    if match is None:
        raise ValueError(f"cannot parse source fps from {name!r}")
    return float(match.group(1))


def parse_size(name: str) -> tuple[int, int]:
    """``..._1920x1080_...`` -> ``(1080, 1920)``; raises otherwise."""
    match = _SIZE_RE.search(name)
    if match is None:
        raise ValueError(f"cannot parse source size from {name!r}")
    return int(match.group(2)), int(match.group(1))


def list_clips(root: str, set_name: str) -> list[ClipSpec]:
    """Every ``.yuv`` sequence of one set (copyright/meta files skipped)."""
    if set_name not in SETS:
        raise KeyError(f"unknown set {set_name!r}; expected one of {sorted(SETS)}")
    directory = os.path.join(root, SETS[set_name])
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"missing test directory {directory}")
    out: list[ClipSpec] = []
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(".yuv"):
            continue
        height, width = parse_size(name)
        out.append(
            ClipSpec(
                name=os.path.splitext(name)[0],
                path=os.path.join(directory, name),
                source_fps=parse_fps(name),
                source_height=height,
                source_width=width,
                set_name=set_name,
            )
        )
    if not out:
        raise FileNotFoundError(f"no .yuv clips under {directory}")
    return out


def decode_clip(
    path: str,
    frames: int = 33,
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
    fps: float = FPS,
    source_fps: float | None = None,
    source_height: int | None = None,
    source_width: int | None = None,
    ffmpeg: str = DEFAULT_FFMPEG,
) -> torch.Tensor:
    """Decode ``frames`` frames of a raw YUV420 sequence as ``(T,3,H,W)`` uint8.

    The source geometry has to be known (raw YUV has no header).  Either pass
    the three ``source_*`` values or let them be parsed from the file name.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    name = os.path.basename(path)
    if source_fps is None:
        source_fps = parse_fps(name)
    if source_height is None or source_width is None:
        parsed_h, parsed_w = parse_size(name)
        source_height = source_height or parsed_h
        source_width = source_width or parsed_w

    from ..data import decode_yuv_clip

    return decode_yuv_clip(
        path,
        frames,
        source_height=int(source_height),
        source_width=int(source_width),
        source_fps=float(source_fps),
        fps=fps,
        height=height,
        width=width,
        ffmpeg=ffmpeg,
    )


def decode_filtered(
    path: str,
    frames: int,
    *,
    vf: str,
    raw: tuple[int, int, float] | None = None,
    height: int = HEIGHT,
    width: int = WIDTH,
    ffmpeg: str = DEFAULT_FFMPEG,
) -> torch.Tensor:
    """Decode with an explicit filter chain (``raw`` = ``(h, w, fps)`` for YUV).

    ``raw`` is only needed for headerless rawvideo input; mp4/mkv take the
    plain ``-i`` path.  The output is ``(T,3,height,width)`` uint8 rgb24.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if raw is not None:
        source_height, source_width, source_fps = raw
        command += [
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", f"{source_width}x{source_height}",
            "-r", f"{source_fps:g}",
        ]
    command += [
        "-i", path,
        "-vf", vf,
        "-frames:v", str(frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    result = subprocess.run(command, check=True, capture_output=True).stdout
    frame_bytes = height * width * 3
    available = len(result) // frame_bytes
    if available < frames:
        raise ValueError(
            f"{os.path.basename(path)}: needed {frames} frames, got {available}"
        )
    buffer = np.frombuffer(result, dtype=np.uint8, count=frames * frame_bytes)
    buffer = buffer.reshape(frames, height, width, 3)
    return torch.from_numpy(buffer.copy()).permute(0, 3, 1, 2).contiguous()


def collect(
    root: str,
    sets: tuple[str, ...] = ("hevc_b", "uvg"),
    *,
    max_clips: int = 0,
) -> list[ClipSpec]:
    """List clips of every requested set; ``max_clips`` caps per set."""
    out: list[ClipSpec] = []
    for set_name in sets:
        clips = list_clips(root, set_name)
        if max_clips > 0:
            clips = clips[:max_clips]
        out.extend(clips)
    return out
