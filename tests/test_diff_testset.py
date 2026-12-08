"""Unit tests for the diffusion-group test-set reader (CPU only)."""

from __future__ import annotations

import os

import pytest

from wavear.diff.testset import (
    ClipSpec,
    collect,
    decode_clip,
    decode_filtered,
    list_clips,
    parse_fps,
    parse_size,
)


def test_parse_fps_from_both_naming_schemes():
    assert parse_fps("Beauty_1920x1080_120fps_420_8bit_YUV.yuv") == 120.0
    assert parse_fps("BasketballDrive_1920x1080_60fps.yuv") == 60.0
    assert parse_fps("Kimono_1920x1080_24fps.yuv") == 24.0
    with pytest.raises(ValueError):
        parse_fps("clip_without_rate.yuv")


def test_parse_size_returns_height_width():
    assert parse_size("Beauty_1920x1080_120fps_420_8bit_YUV.yuv") == (1080, 1920)
    # HEVC-D/C style names
    assert parse_size("BQSquare_416x240_60fps.yuv") == (240, 416)
    with pytest.raises(ValueError):
        parse_size("no_size_here.yuv")


def test_list_clips_skips_non_yuv_and_reads_metadata(tmp_path):
    uvg = tmp_path / "UVG"
    uvg.mkdir()
    (uvg / "Beauty_1920x1080_120fps_420_8bit_YUV.yuv").write_bytes(b"")
    (uvg / "Jockey_1920x1080_120fps_420_8bit_YUV.yuv").write_bytes(b"")
    (uvg / "Beauty_Copyright.txt").write_text("copyright", encoding="utf-8")
    (uvg / "meta.json").write_text("{}")

    clips = list_clips(str(tmp_path), "uvg")
    assert [clip.name for clip in clips] == [
        "Beauty_1920x1080_120fps_420_8bit_YUV",
        "Jockey_1920x1080_120fps_420_8bit_YUV",
    ]
    first = clips[0]
    assert first.set_name == "uvg"
    assert first.source_fps == 120.0
    assert (first.source_height, first.source_width) == (1080, 1920)
    assert first.as_dict()["source_fps"] == 120.0


def test_list_clips_unknown_set_and_missing_dir(tmp_path):
    with pytest.raises(KeyError):
        list_clips(str(tmp_path), "mcl_jcv")
    with pytest.raises(FileNotFoundError):
        list_clips(str(tmp_path), "hevc_b")


def test_decode_clip_rejects_bad_frames():
    with pytest.raises(ValueError):
        decode_clip("whatever.yuv", 0)
    with pytest.raises(ValueError):
        decode_filtered("whatever.mp4", 0, vf="scale=1280:720")


def test_decode_clip_requires_parsable_source_fps():
    with pytest.raises(ValueError):
        decode_clip("Beauty.yuv", 2)  # no 1920x1080 / fps in the name


def test_collect_caps_per_set(tmp_path):
    for set_name, sub in (("hevc_b", "HEVC/B"), ("uvg", "UVG")):
        directory = tmp_path / sub
        directory.mkdir(parents=True)
        for i in range(3):
            (directory / f"clip{i}_1920x1080_24fps.yuv").write_bytes(b"")
    clips = collect(str(tmp_path), ("hevc_b", "uvg"), max_clips=2)
    assert len(clips) == 4
    assert [clip.set_name for clip in clips] == ["hevc_b", "hevc_b", "uvg", "uvg"]
    assert all(isinstance(clip, ClipSpec) for clip in clips)
    assert os.path.basename(clips[0].path) == "clip0_1920x1080_24fps.yuv"
