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

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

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


#: file types that count as test videos when a directory is passed
TEST_EXTS = (".mp4", ".mkv", ".webm", ".yuv", ".avi", ".mov")

#: ``Beauty_1920x1080_120fps_420_8bit_YUV.yuv`` / ``BQTerrace_1920x1080_60fps.yuv``
YUV_NAME_RE = re.compile(r"(\d{3,5})x(\d{3,5})_([\d.]+)fps")


def parse_yuv_name(path: str) -> dict:
    """Source ``width / height / fps`` encoded in a raw YUV filename."""
    match = YUV_NAME_RE.search(os.path.basename(path))
    if match is None:
        raise ValueError(f"cannot parse WxH/fps from {path!r}")
    return {
        "width": int(match.group(1)),
        "height": int(match.group(2)),
        "fps": float(match.group(3)),
    }


def decode_yuv(
    path: str,
    frames: int,
    start: int = 0,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    out_width: int = WIDTH,
    out_height: int = HEIGHT,
    ffmpeg: str = DEFAULT_FFMPEG,
) -> torch.Tensor:
    """Decode ``frames`` from a raw ``yuv420p`` file, resized to 720p.

    Test sets (HEVC-B / UVG) are 1920x1080; the codec contract is 1280x720, so
    this is an explicit resize (record it in RESULT).  Source W/H/fps come from
    the filename unless passed.
    """
    info = parse_yuv_name(path)
    width = info["width"] if width is None else width
    height = info["height"] if height is None else height
    fps = info["fps"] if fps is None else fps
    if frames < 1 or start < 0:
        raise ValueError(f"bad frames={frames} start={start}")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", f"{width}x{height}", "-r", str(fps),
    ]
    if start > 0:
        cmd += ["-ss", f"{start / fps:.6f}"]
    cmd += [
        "-i", path,
        "-vf", f"scale={out_width}:{out_height}:flags=bicubic,setsar=1",
        "-frames:v", str(frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = out_height * out_width * 3
    available = len(raw) // frame_bytes
    if available < frames:
        raise ValueError(
            f"{path}: needed {frames} frames, decoded {available} "
            f"(source {width}x{height}@{fps})"
        )
    buffer = np.frombuffer(raw, dtype=np.uint8, count=frames * frame_bytes)
    buffer = buffer.reshape(frames, out_height, out_width, 3)
    return torch.from_numpy(buffer.copy()).permute(0, 3, 1, 2).contiguous()


def clip_key(path: str) -> str:
    """Basename without extension, used for the test-overlap check."""
    return os.path.splitext(os.path.basename(path))[0]


def list_test_files(path: str) -> list[str]:
    """A text list of paths, or every video file under a directory."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(path)
    if root.is_dir():
        return [
            str(p) for p in root.rglob("*") if p.suffix.lower() in TEST_EXTS
        ]
    return [
        line.strip()
        for line in root.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_overlap(prog_paths: list[str], test_paths: list[str]) -> dict:
    """Clip-name intersection between the training corpus and the test set."""
    prog = {clip_key(p) for p in prog_paths}
    test = {clip_key(p) for p in test_paths}
    inter = sorted(prog & test)
    return {
        "prog_clips": len(prog),
        "test_clips": len(test),
        "count": len(inter),
        "examples": inter[:5],
        "overlap": "clean" if not inter else "LEAK",
    }


# ----------------------------------------------------------------------
# provenance / 720p guard (DESIGN_REPLY §6)
# ----------------------------------------------------------------------
def sha256_file(path: str, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def split_checksum(split: dict) -> str:
    """Canonical content hash (sorted lists, no paths order dependence)."""
    payload = {
        "source": split.get("source"),
        "seed": split.get("seed"),
        "clip_frames": split.get("clip_frames"),
        "train": sorted(split.get("train", [])),
        "val": sorted(split.get("val", [])),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_PROBE_CACHE: dict[tuple[str, int, int], dict] = {}


def parse_ffmpeg_probe(text: str) -> dict:
    """Extract width/height/fps/duration from ``ffmpeg -i`` stderr."""
    size = re.search(r"(\d{2,5})x(\d{2,5})", text)
    if size is None:
        tail = text.strip().splitlines()[-3:]
        raise ValueError(f"cannot parse video size from ffmpeg output: {tail}")
    width, height = int(size.group(1)), int(size.group(2))
    fps_match = re.search(r"([\d.]+)\s+fps", text)
    fps = float(fps_match.group(1)) if fps_match else None
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", text)
    duration = None
    if dur_match:
        h, m, s = dur_match.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    frames_est = None
    if duration is not None and fps:
        frames_est = int(round(duration * fps))
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration,
        "frames_est": frames_est,
    }


def probe_video(path: str, *, ffmpeg: str = DEFAULT_FFMPEG) -> dict:
    """``ffmpeg -i`` probe, cached by (path, mtime, size).

    ``ffmpeg -i`` exits non-zero (no output file); the stream info is on stderr.
    A shared-library failure (e.g. host glibc vs the container) is surfaced as
    a clear error instead of a misleading parse error.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    stat = os.stat(path)
    key = (os.path.abspath(path), int(stat.st_mtime), stat.st_size)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", path],
        capture_output=True,
        text=True,
        check=False,
    )
    text = (proc.stderr or "") + (proc.stdout or "")
    if "error while loading shared libraries" in text:
        raise RuntimeError(
            f"{ffmpeg} cannot run here (shared-library error); run inside the "
            "project container.  Output:\n" + text.strip()[-800:]
        )
    info = parse_ffmpeg_probe(text)
    info["path"] = path
    _PROBE_CACHE[key] = info
    return info


def assert_source_720p(path: str, *, ffmpeg: str = DEFAULT_FFMPEG) -> dict:
    """DESIGN_REPLY §6: never silently resize a progvc720 clip."""
    info = probe_video(path, ffmpeg=ffmpeg)
    if (info["width"], info["height"]) != (WIDTH, HEIGHT):
        raise ValueError(
            f"{path}: source is {info['width']}x{info['height']}, expected "
            f"{WIDTH}x{HEIGHT}; refusing to resize silently"
        )
    if info["fps"] is not None and abs(info["fps"] - FPS) > 0.5:
        raise ValueError(f"{path}: source fps is {info['fps']}, expected {FPS}")
    return info


def decode_clip(
    path: str,
    frames: int,
    start: int = 0,
    *,
    ffmpeg: str = DEFAULT_FFMPEG,
    height: int = HEIGHT,
    width: int = WIDTH,
    require_720p: bool = True,
    seek: bool = False,
) -> torch.Tensor:
    """Decode ``frames`` from ``start`` as ``(T, 3, H, W)`` uint8.

    ``require_720p`` (default) asserts the **source** is 1280x720 / 16 fps
    before any scaling; test sets (UVG 1080p) must pass ``require_720p=False``
    and record the resize.  The ffmpeg scale filter then only normalises SAR.

    ``seek`` uses input seeking (``-ss start/fps``) instead of decoding from
    frame 0; it is exact for CFR 16 fps media (verify against ``seek=False``
    when a new corpus is added).
    """
    if frames < 1 or start < 0:
        raise ValueError(f"bad window frames={frames} start={start}")
    if require_720p:
        assert_source_720p(path, ffmpeg=ffmpeg)
    do_seek = bool(seek and start > 0)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if do_seek:
        cmd += ["-ss", f"{start / FPS:.6f}"]
    cmd += [
        "-i", path,
        "-vf", f"scale={width}:{height}:flags=bicubic,setsar=1",
    ]
    if do_seek:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = height * width * 3
    available = len(raw) // frame_bytes
    if do_seek:
        if available < frames:
            raise ValueError(
                f"{path}: seek {start} needed {frames} frames, decoded {available}"
            )
        buffer = np.frombuffer(raw, dtype=np.uint8, count=frames * frame_bytes)
        buffer = buffer.reshape(frames, height, width, 3)
    else:
        if available < start + frames:
            raise ValueError(
                f"{path}: needed {start + frames} frames, decoded {available} "
                f"({len(raw)} bytes)"
            )
        buffer = np.frombuffer(raw, dtype=np.uint8, count=available * frame_bytes)
        buffer = buffer.reshape(available, height, width, 3)[start : start + frames]
    return torch.from_numpy(buffer.copy()).permute(0, 3, 1, 2).contiguous()


def decode_yuv_clip(
    path: str,
    frames: int,
    *,
    source_height: int,
    source_width: int,
    source_fps: float,
    fps: float = FPS,
    height: int = HEIGHT,
    width: int = WIDTH,
    ffmpeg: str = DEFAULT_FFMPEG,
) -> torch.Tensor:
    """Raw YUV420 8-bit -> ``(T,3,H,W)`` uint8, resampled to ``fps`` then scaled.

    The **one** reader for the test sets.  Encoding, decoding and the VAE-only
    bracket all have to see the same pixels, so nothing else should decode a
    ``.yuv`` file: the AR eval used to hand-roll BT.601 full-range, while the
    data are limited-range BT.709, which biased every reconstruction.

    ``fps`` runs before ``scale`` so ffmpeg decimates at source resolution
    (nearest-frame selection, no interpolation); ``-r source_fps`` is what
    tells ffmpeg the raw stream's rate.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    if source_height < 2 or source_width < 2:
        raise ValueError(f"bad source size {source_height}x{source_width}")
    if source_height % 2 or source_width % 2:
        raise ValueError(f"YUV420 needs even dimensions, got {source_height}x{source_width}")
    if source_fps <= 0 or fps <= 0:
        raise ValueError(f"bad fps: source={source_fps}, out={fps}")

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", f"{source_width}x{source_height}",
        "-r", f"{source_fps:g}",
        "-i", path,
        "-vf", f"fps={fps:g},scale={width}:{height}:flags=bicubic,setsar=1",
        "-frames:v", str(frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    frame_bytes = height * width * 3
    available = len(raw) // frame_bytes
    if available < frames:
        raise ValueError(
            f"{os.path.basename(path)}: needed {frames} frames at {fps:g} fps, "
            f"got {available}"
        )
    buffer = np.frombuffer(raw, dtype=np.uint8, count=frames * frame_bytes)
    buffer = buffer.reshape(frames, height, width, 3)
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
    #: ``True`` = sample with replacement (r01/r02).  ``False`` = one shuffled
    #: pass over the split per epoch, so 4k samples do not repeat clips
    #: (PLAN_r03 §3: 5k pool, 0.8 epoch).
    replace: bool = True

    def __post_init__(self) -> None:
        self.clips = list(self.split[self.root_key])
        if not self.clips:
            raise ValueError(f"split has no {self.root_key} clips")
        self.rng = np.random.default_rng(self.seed)
        self.clip_frames = int(self.split.get("clip_frames", 81))
        self._queue: list[str] = []
        self.epochs = 0

    def skip(self, count: int) -> None:
        """Advance the stream by ``count`` samples (resume without replaying data).

        The RNG is consumed exactly as :meth:`sample` would, so a run resumed at
        step ``n`` continues the same no-replacement epoch instead of restarting
        it and re-sampling clips already seen (PLAN_r03 §3).
        """
        for _ in range(int(count)):
            self.sample()

    def sample(self) -> tuple[str, int]:
        if self.replace:
            clip = self.clips[int(self.rng.integers(len(self.clips)))]
        else:
            if not self._queue:
                order = self.rng.permutation(len(self.clips))
                self._queue = [self.clips[int(i)] for i in order]
                self.epochs += 1
            clip = self._queue.pop()
        hi = max(self.clip_frames - self.frames, 0)
        start = int(self.rng.integers(hi + 1)) if hi else 0
        return clip, start
