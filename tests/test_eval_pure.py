"""Pure parts of wavear.eval: stream packing order and rate accounting.

The YUV reader moved to ``wavear.data.decode_yuv_clip`` (one canonical pixel
path for encode, decode and metrics).  The model-dependent decode loop is
pinned by ``tests/test_eval_contract.py`` on a random trunk (GPU).
"""

from __future__ import annotations

import pytest
import torch

from wavear.eval import encode_stream, header_for, stream_stats, tx_cells
from wavear.grid import Grid, Scale
from wavear.mrtc import gop_plan
from wavear.protocol import Bitstream, RawBitCoder
from wavear.token import ClipCodes


def tiny(frames: int = 4, scales: int = 3) -> Grid:
    return Grid(scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)), frames=frames)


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


def test_psnr_per_frame_extremes() -> None:
    from wavear.eval_metrics import psnr_per_frame

    x = torch.rand(1, 3, 2, 8, 8)
    same = psnr_per_frame(x, x)
    assert torch.all(same > 60), same  # identical frames -> huge dB
    # constant error of 1.0 -> mse 1 -> 10*log10(4/1) = 6.02 dB
    off = psnr_per_frame(torch.ones(1, 3, 2, 4, 4), torch.zeros(1, 3, 2, 4, 4))
    assert torch.allclose(off, torch.full((2,), float(10 * torch.log10(torch.tensor(4.0)))), atol=1e-4)
