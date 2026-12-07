"""Data guard: ffmpeg probe parsing, 720p assertion, split checksum."""

from __future__ import annotations

import hashlib

import pytest

from wavear.data import (
    assert_source_720p,
    parse_ffmpeg_probe,
    sha256_file,
    split_checksum,
)

SAMPLE = """\
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'part_0012/x.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:11.81, start: 0.000000, bitrate: 1174 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 16 fps, 16 tbr, 16384 tbn
"""


def test_parse_ffmpeg_probe() -> None:
    info = parse_ffmpeg_probe(SAMPLE)
    assert (info["width"], info["height"]) == (1280, 720)
    assert info["fps"] == 16.0
    assert info["duration_s"] == pytest.approx(11.81)
    assert info["frames_est"] == 189


def test_parse_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_ffmpeg_probe("no stream here")


def test_assert_source_720p(monkeypatch) -> None:
    good = {"width": 1280, "height": 720, "fps": 16.0}
    monkeypatch.setattr("wavear.data.probe_video", lambda *a, **k: good)
    assert assert_source_720p("x.mp4")["width"] == 1280
    monkeypatch.setattr(
        "wavear.data.probe_video", lambda *a, **k: {"width": 1920, "height": 1080, "fps": 30.0}
    )
    with pytest.raises(ValueError):
        assert_source_720p("x.mp4")


def test_assert_source_rejects_wrong_fps(monkeypatch) -> None:
    monkeypatch.setattr(
        "wavear.data.probe_video", lambda *a, **k: {"width": 1280, "height": 720, "fps": 30.0}
    )
    with pytest.raises(ValueError):
        assert_source_720p("x.mp4")


def test_split_checksum_is_order_independent() -> None:
    a = {"source": "progvc720", "seed": 0, "clip_frames": 81, "train": ["b", "a"], "val": ["c"]}
    b = {"source": "progvc720", "seed": 0, "clip_frames": 81, "train": ["a", "b"], "val": ["c"]}
    assert split_checksum(a) == split_checksum(b)
    b["seed"] = 1
    assert split_checksum(a) != split_checksum(b)


def test_sha256_file(tmp_path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"progvc720")
    assert sha256_file(str(path)) == hashlib.sha256(b"progvc720").hexdigest()
