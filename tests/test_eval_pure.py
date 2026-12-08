"""Pure parts of wavear.eval: YUV input, stream packing order, rate accounting.

The model-dependent decode loop is exercised on G121 (0.25M smoke) because it
needs the 2B checkpoint; everything that can silently be wrong without a GPU is
pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wavear.eval import (
    encode_stream,
    header_for,
    read_yuv420,
    stream_stats,
    tx_cells,
    yuv420_frame_indices,
    yuv_to_rgb,
)
from wavear.grid import Grid, Scale
from wavear.ip import IPPlan
from wavear.mrtc import gop_plan
from wavear.protocol import Bitstream, RawBitCoder
from wavear.token import ClipCodes


def tiny(frames: int = 4, scales: int = 3) -> Grid:
    return Grid(scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)), frames=frames)


def test_frame_indices_120_to_16() -> None:
    idx = yuv420_frame_indices(17, 120.0, 16.0)
    assert idx[0] == 0 and idx[1] == 8 and idx[2] == 15  # round(2*7.5)=15
    assert idx == sorted(idx)


def test_yuv_to_rgb_known_values() -> None:
    # BT.601 full range: Y=U=V=128 is mid grey; Y=235,U=V=128 is near white
    yuv = torch.zeros(2, 3, 2, 2, dtype=torch.uint8)
    yuv[0] = 128
    yuv[1, 0] = 235
    yuv[1, 1:] = 128
    rgb = yuv_to_rgb(yuv)
    grey = 128.0 / 127.5 - 1.0
    assert torch.allclose(rgb[0], torch.full((1, 2, 2), grey), atol=1e-6)
    assert rgb[1].mean() > 0.8


def test_read_yuv420_selects_frames(tmp_path) -> None:
    h, w, frames = 4, 6, 3
    frame_bytes = h * w * 3 // 2
    blob = bytearray()
    for i in range(frames):
        blob += bytes([10 * i] * (h * w))          # Y
        blob += bytes([128] * (h * w // 2))        # U then V
    path = tmp_path / "clip.yuv"
    path.write_bytes(bytes(blob))
    out = read_yuv420(str(path), h, w, [0, 2])
    assert out.shape == (2, 3, h, w)
    assert out[0, 0].max() == 0 and out[1, 0].max() == 20
    with pytest.raises(ValueError):
        read_yuv420(str(path), h, w, [3])


def test_stream_packing_order_matches_the_plan() -> None:
    grid = tiny(frames=4, scales=3)
    plan = gop_plan(grid, k_tx=1, i_period=4)
    torch.manual_seed(0)
    codes = ClipCodes(
        q_by_cell={(k, t): torch.zeros(1, 4, grid.scale(k).height, grid.scale(k).width)
                   for t in range(4) for k in range(3)},
        bits_by_cell={(k, t): torch.randint(0, 2, (1, grid.cell_tokens(k), 32)).float()
                      for t in range(4) for k in range(3)},
        scale_schedule=tuple((1, s.height, s.width) for s in grid.scales),
    )
    header = header_for(grid, plan, 8, 8)
    stream = encode_stream(codes, plan, header)

    order = tx_cells(plan)
    expected = torch.cat([codes.bits_by_cell[c].reshape(-1) for c in order]).bool()
    got = RawBitCoder().decode(stream.payload)[: expected.numel()]
    assert torch.equal(got, expected), "payload order must be frame-major, scale-ascending"

    # round trip through bytes
    restored = Bitstream.from_bytes(stream.to_bytes())
    assert restored.header == header


def test_stream_stats_counts_i_frames_and_header() -> None:
    grid = tiny(frames=4, scales=3)
    plan = gop_plan(grid, k_tx=1, i_period=4)
    header = header_for(grid, plan, 720, 1280)
    stream = Bitstream(header=header, payload=b"\x00\x01", side={"gain": b"\x02"})
    stats = stream_stats(header=header, plan=plan, grid=grid, stream=stream,
                         payload_bits_read=16, tx_nll=100.0)
    tx = tx_cells(plan)
    expected_tokens = sum(grid.cell_tokens(c[0]) for c in tx)
    i_tokens = sum(grid.cell_tokens(c[0]) for c in tx if plan.is_i(c[1]))
    assert stats["tx_tokens"] == expected_tokens
    assert stats["i_tokens"] == i_tokens > 0, "I frame bits must be counted"
    overhead = 8 * (len(header.to_bytes()) + 1)
    assert stats["nominal_bits"] == expected_tokens * 32 + overhead
    assert stats["rate_bits_ideal"] == 100.0 + overhead
    assert stats["nominal_bpp"] == pytest.approx(
        (expected_tokens * 32 + overhead) / (720 * 1280 * 4)
    )
