"""Bitstream header / container tests (D6, D7).

There is no entropy coder yet (owner: do not write rANS).  These tests make
sure the *container* is self-describing and that every decoded field matches
what the encoder planned, because a header bug is only visible after a full
encode/decode round trip.
"""

from __future__ import annotations

import pytest
import torch

from wavear.grid import Grid, Scale
from wavear.ip import plan_for_grid
from wavear.protocol import (
    FLAG_HAS_CORRECTION,
    MAGIC,
    Bitstream,
    Header,
    RawBitCoder,
)


def tiny_grid(frames: int = 33, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def make_header(**kwargs) -> Header:
    grid = tiny_grid()
    plan = plan_for_grid(grid, k_tx=2)
    params = dict(height=720, width=1280, mask_id="ben")
    params.update(kwargs)
    return Header.for_plan(plan, grid, **params)


def test_header_round_trip() -> None:
    header = make_header(caption=True)
    data = header.to_bytes()
    restored, used = Header.from_bytes(data)
    assert used == len(data)
    assert restored == header
    assert restored.i_flags == header.i_flags
    assert restored.i_frame_indices() == (0,)


def test_header_for_plan_matches_the_plan() -> None:
    grid = tiny_grid(frames=33)
    plan = plan_for_grid(grid, k_tx=3)
    header = Header.for_plan(plan, grid, height=720, width=1280)
    assert header.frames == plan.frames
    assert header.scales == grid.num_scales
    assert header.k_tx == 3
    assert header.i_period == plan.resolved_i_period
    assert header.i_flags == tuple(plan.is_i(t) for t in range(plan.frames))
    assert header.ref_distance(0) is None
    assert header.ref_distance(1) == 1
    assert header.ref_distance(32) == 32
    assert header.mask_id == "ben"
    assert header.gen_mode == "argmax"
    assert header.has_correction is False


def test_header_multiple_i_frames_round_trip() -> None:
    grid = tiny_grid(frames=129)
    plan = plan_for_grid(grid, k_tx=1, i_period=32)
    header = Header.for_plan(plan, grid, height=720, width=1280, mask_id="a2")
    restored, _ = Header.from_bytes(header.to_bytes())
    assert restored.i_frame_indices() == (0, 32, 64, 96, 128)
    assert restored.ref_distance(33) == 1
    assert restored.ref_distance(31) == 31


def test_header_bpp_denominator() -> None:
    header = make_header()
    assert header.pixels_per_frame == 720 * 1280
    assert header.bpp(720 * 1280 * 33) == pytest.approx(1.0)
    assert header.bpp(720 * 1280 * 33 / 2) == pytest.approx(0.5)


def test_header_rejects_bad_fields() -> None:
    with pytest.raises(ValueError):
        make_header(mask_id="column")
    with pytest.raises(ValueError):
        Header(frames=2, scales=2, k_tx=99, i_period=2, height=64, width=64)
    header = make_header()
    with pytest.raises(ValueError):
        Header(
            frames=3,
            scales=2,
            k_tx=1,
            i_period=32,
            height=64,
            width=64,
            i_flags=(True,),  # wrong length
        )


def test_header_rejects_bad_magic_and_trailing_bits() -> None:
    data = make_header().to_bytes()
    bad = b"XXXX" + data[4:]
    with pytest.raises(ValueError):
        Header.from_bytes(bad)
    header, _ = Header.from_bytes(data)
    assert header.to_bytes()[:4] == MAGIC
    with pytest.raises(ValueError):
        Header.from_bytes(data[:-5])


def test_bitstream_round_trip_counts_every_byte() -> None:
    header = make_header()
    payload = bytes(range(17))
    side = {"gain": b"\x01\x02\x03", "motion": b"\x00" * 5}
    stream = Bitstream(header=header, payload=payload, side=side)
    blob = stream.to_bytes()
    restored = Bitstream.from_bytes(blob)
    assert restored.header == header
    assert restored.payload == payload
    assert restored.side == side
    assert restored.total_bytes() == len(blob)

    audit = restored.audit()
    assert audit["bitstream_bytes"] == len(blob)
    assert audit["payload_bytes"] == len(payload)
    assert audit["side_bytes"] == {"gain": 3, "motion": 5}
    assert audit["header_bytes"] == len(header.to_bytes())


def test_bitstream_rejects_trailing_bytes() -> None:
    blob = Bitstream(header=make_header(), payload=b"\x00").to_bytes()
    with pytest.raises(ValueError):
        Bitstream.from_bytes(blob + b"\x00")


def test_raw_coder_round_trip_ignores_probabilities() -> None:
    coder = RawBitCoder()
    bits = torch.randint(0, 2, (3, 5, 4)).to(torch.bool)
    stream = coder.encode(bits, torch.full(bits.shape, 0.5))
    restored = coder.decode_like(stream, bits)
    assert torch.equal(restored, bits)
    same_again = coder.encode(bits, torch.full(bits.shape, 0.9))
    assert same_again == stream  # probabilities are deliberately unused


def test_correction_flag_is_reserved_and_round_trips() -> None:
    header = make_header(has_correction=True)
    assert header.to_bytes()[:4] == MAGIC
    restored, _ = Header.from_bytes(header.to_bytes())
    assert restored.has_correction is True
    flags = int.from_bytes(header.to_bytes()[6:8], "little")
    assert flags & FLAG_HAS_CORRECTION
