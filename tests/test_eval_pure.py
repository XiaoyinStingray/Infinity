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


def test_arch_from_state_recovers_r03_modules() -> None:
    """The gate's two contract breaks (adapters.0, then lora/input_adapter) must
    be caught by inference from the state keys, not by burning a 15-min job."""
    import torch

    from wavear.eval import arch_from_state

    t = torch.zeros(1)
    state = {
        "adapters.0.gamma": t,
        "adapters.1.gamma": t,
        "adapters.31.gamma": t,
        "lora.b0_mat_qkv.A": torch.zeros(16, 8),
        "lora.b0_mat_qkv.B": torch.zeros(24, 16),
        "input_adapter.0.weight": t,
        "p_head.weight": t,
        "roles.weight": t,
    }
    arch = arch_from_state(state)
    assert arch["adapter_layers"] == (0, 1, 31)
    assert arch["lora_rank"] == 16
    assert arch["input_adapter"] is True
    assert arch["p_head"] is True

    # an r02-style milestone: 8 adapters (every 4th), no P-only modules
    r02 = {f"adapters.{i}.gamma": t for i in (3, 7, 11, 15, 19, 23, 27, 31)}
    a2 = arch_from_state(r02)
    assert a2["adapter_layers"] == (3, 7, 11, 15, 19, 23, 27, 31)
    assert a2["lora_rank"] == 0
    assert a2["input_adapter"] is False and a2["p_head"] is False

    # no checkpoint at all (gamma=0) -> falls back to the CLI/default arch
    a3 = arch_from_state({}, fallback={"adapter_every": 4, "lora_rank": 0})
    assert a3["adapter_layers"] is None and a3["adapter_every"] == 4


def test_decode_stream_forces_no_grad() -> None:
    """Regression: a decorator got displaced and the 17-frame decode built a graph
    (22.5 GiB).  The guarantee must live inside decode_stream, not in a decorator."""
    import inspect

    from wavear import eval as ev

    src = inspect.getsource(ev.decode_stream)
    assert "torch.no_grad()" in src, "decode_stream must enter no_grad itself"
    assert "with torch.no_grad()" in src


def test_retained_frames_keeps_only_the_anchor_and_recent() -> None:
    """Cache eviction: with 32 adapters / 17 frames, keeping everything is ~24 GiB
    (the T=17 eval OOM).  Only frame 0 (the I anchor) and the previous frame can
    still be referenced, so those are what must survive."""
    from wavear.grid import Scale, Grid
    from wavear.ip import IPPlan
    from wavear.infinity_trunk import TemporalInfinity

    K, T = 3, 6
    grid = Grid(scales=tuple(Scale(i, i + 1, i + 1) for i in range(K)), frames=T)
    plan = IPPlan(frames=T, num_scales=K, k_tx=1, i_period=T)
    stub = TemporalInfinity.__new__(TemporalInfinity)
    stub.grid, stub.plan, stub.geometry = grid, plan, "ben"
    for t in range(1, T - 1):
        keep = stub._retained_frames(t)
        assert 0 in keep, f"the I anchor must be retained at t={t}, got {keep}"
        assert max(keep) <= T - 1
        assert len(keep) < T, f"no eviction at t={t}: {keep}"
