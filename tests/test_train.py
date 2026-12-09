"""Training-loop tests with a CPU fake trunk.

The real trunk needs weights and CUDA; what must be right *before* that is the
loss layout (Infinity's per-bit cross entropy), the transmitted-set accounting
(``k_tx`` must not touch the forward), the gate / ratio logging, and the fact
that ``freeze_trunk=True`` really only optimises the new parameters.
"""

from __future__ import annotations

import json
import os

import pytest
import torch
import torch.nn as nn

from wavear.grid import Grid, Scale
from wavear.ip import IPPlan
from wavear.layout import VideoLayout
from wavear.model import CellInput, assemble_input
from wavear.temporal import DenseTemporal, RefRoles, TemporalAdapter
from wavear.token import ClipCodes, codesum_at, ref_frame_cells, same_frame_cells
from wavear.train import (
    TrainConfig,
    bit_cross_entropy,
    cells_of,
    count_kv_tokens,
    gather_targets,
    gate_stats,
    ideal_bits,
    run,
    sample_k_tx,
    sample_window,
    step_metrics,
    trainable_parameters,
    tx_cells,
)


class FakeTrunk(nn.Module):
    """Real input assembly + real gates, token-wise head instead of blocks."""

    def __init__(self, grid, plan, dim: int = 8, d_bits: int = 4) -> None:
        super().__init__()
        self._grid = grid
        self._plan = plan
        self.C = dim
        self.roles = RefRoles(dim)
        self.dense = DenseTemporal(num_scales=3, dim=dim)
        self.dense.roles = self.roles
        self.adapters = nn.ModuleDict(
            {"3": TemporalAdapter(dim=dim, num_heads=2, max_dt=32, roles=self.roles)}
        )
        self.head = nn.Linear(dim, 2 * d_bits)
        self.d_bits = d_bits

    def forward(self, x):
        return self.head(x)

    def forward_window(
        self, codes, text, *, frames=None, cache=None, prefix=None, grid=None, plan=None
    ):
        grid = grid if grid is not None else self._grid
        plan = plan if plan is not None else self._plan
        layout = VideoLayout.build(grid, plan, frames)
        inputs = {}
        for t in layout.frames:
            for k in range(layout.grid.num_scales):
                cell = (k, t)
                same = codesum_at(
                    codes.q_by_cell, layout.grid, cell, same_frame_cells(layout.grid, cell)
                )
                short = long = None
                if not plan.is_i(t):
                    short = codesum_at(
                        codes.q_by_cell,
                        layout.grid,
                        cell,
                        ref_frame_cells(layout.grid, k, plan.short_ref(t)),
                    )
                    if plan.long_ref(t) != plan.short_ref(t):
                        long = codesum_at(
                            codes.q_by_cell,
                            layout.grid,
                            cell,
                            ref_frame_cells(layout.grid, k, plan.long_ref(t)),
                        )
                inputs[cell] = CellInput(same=same, short=short, long=long, extra=None)
        x = assemble_input(layout, self.dense, inputs, embed=self.embed, sos=text)
        return self(x), x, layout

    def embed(self, x):
        return x.flatten(2).transpose(1, 2)  # (B,d,h,w) -> (B,N,d)


def make_case(frames: int = 4, scales: int = 3, d_vae: int = 4, d_bits: int = 4):
    grid = Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)), frames=frames
    )
    plan = IPPlan(frames=frames, num_scales=scales, k_tx=1, i_period=frames)
    torch.manual_seed(0)
    codes = ClipCodes(
        q_by_cell={
            (k, t): torch.randn(1, d_vae, grid.scale(k).height, grid.scale(k).width)
            for t in range(frames)
            for k in range(scales)
        },
        bits_by_cell={
            (k, t): torch.randint(0, 2, (1, grid.cell_tokens(k), d_bits)).float()
            for t in range(frames)
            for k in range(scales)
        },
        scale_schedule=tuple((1, s.height, s.width) for s in grid.scales),
    )
    trunk = FakeTrunk(grid, plan, dim=d_vae, d_bits=d_bits)
    text = torch.zeros(1, 1, d_vae)
    return grid, plan, codes, trunk, text


# ----------------------------------------------------------------------
def test_bit_cross_entropy_matches_torch() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 12)
    bits = torch.randint(0, 2, (2, 5, 6)).float()
    got = bit_cross_entropy(logits, bits)
    assert got.shape == (2, 5, 6)
    reference = torch.nn.functional.cross_entropy(
        logits.reshape(2, 5, 6, 2).permute(0, 3, 1, 2), bits.long(), reduction="none"
    )
    assert torch.allclose(got, reference)

    with pytest.raises(ValueError):
        bit_cross_entropy(torch.randn(1, 4, 10), torch.zeros(1, 4, 6))


def test_tx_cells_respects_i_frames_and_k_tx() -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    layout = VideoLayout.build(grid, plan, frames=(0, 1))
    keep = tx_cells(plan, layout, k_tx=1)
    assert [(c[0], c[1]) for c in keep] == [(0, 0), (1, 0), (2, 0), (0, 1)]
    assert layout.grid.cell_tokens(0) == 1


def test_codec_bpp_includes_i_frame_but_p_frame_proxy_is_separate() -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    window = (1, 2)
    layout = VideoLayout.build(grid, plan, window)
    logits, _, _ = trunk.forward_window(codes, text, frames=window)
    bits = gather_targets(codes.bits_by_cell, cells_of(layout))

    # Training layout is P-only; the I frame lives outside it.
    i_layout = VideoLayout.build(grid, plan, (0,))
    i_logits, _, _ = trunk.forward_window(codes, text, frames=(0,))
    i_bits = gather_targets(codes.bits_by_cell, cells_of(i_layout))
    i_frame = {
        "tokens": grid.tokens_per_frame,
        "nominal_bits": float(grid.tokens_per_frame * bits.shape[-1]),
        "ideal_bits": ideal_bits(i_logits, i_bits),
    }

    metrics = step_metrics(
        logits=logits.detach(),
        bits=bits,
        layout=layout,
        plan=plan,
        k_tx=1,
        height=64,
        width=64,
        i_frame=i_frame,
    )
    p_tokens = sum(
        grid.cell_tokens(c[0]) for c in tx_cells(plan, layout, 1) if not plan.is_i(c[1])
    )
    p_nominal = p_tokens * bits.shape[-1]
    window_pixels = 64 * 64 * (len(window) + 1)
    assert metrics["nominal_bpp"] == pytest.approx(
        (i_frame["nominal_bits"] + p_nominal) / window_pixels
    )
    assert metrics["p_frame_nominal_bpp"] == pytest.approx(
        p_nominal / (64 * 64 * len(window))
    )
    assert metrics["i_frame_nominal_bits"] == pytest.approx(i_frame["nominal_bits"])
    assert "full_clip_nominal_bpp" not in metrics
    assert metrics["nominal_bpp"] > metrics["p_frame_nominal_bpp"]

    # Eval full clip: the I frame is in the layout, so tx_cells already has it.
    full_layout = VideoLayout.build(grid, plan)
    full_logits, _, _ = trunk.forward_window(codes, text, frames=tuple(full_layout.frames))
    full_bits = gather_targets(codes.bits_by_cell, cells_of(full_layout))
    full = step_metrics(
        logits=full_logits.detach(),
        bits=full_bits,
        layout=full_layout,
        plan=plan,
        k_tx=1,
        height=64,
        width=64,
    )
    assert "full_clip_nominal_bpp" in full
    assert full["full_clip_nominal_bpp"] == pytest.approx(full["nominal_bpp"])
    assert full["full_clip_nominal_bpp"] > 0.0


def test_sample_window_and_k_tx() -> None:
    grid, plan, codes, trunk, text = make_case(frames=8, scales=2)
    cfg = TrainConfig(window=3, k_tx_choices=(0, 1, 2))
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        window = sample_window(plan, cfg, generator)
        assert len(window) == 3
        assert all(not plan.is_i(t) for t in window)
        assert 0 <= sample_k_tx(cfg, generator) <= 2


def test_gate_stats_and_ratio_are_reported() -> None:
    grid, plan, codes, trunk, text = make_case()
    trainable_parameters(trunk)  # smoke
    with torch.no_grad():
        trunk.dense.alpha_s.fill_(0.5)
    logits, _, layout = trunk.forward_window(codes, text, frames=(1,))
    stats = gate_stats(trunk)
    assert stats["gate_short_absmax"] == pytest.approx(float(torch.tanh(torch.tensor(0.5))))
    assert "gamma_absmax" in stats  # adapter present
    ratios = trunk.dense.last_ratio
    assert ratios, "the ||g*ref|| / ||same|| monitor was not filled"
    assert all(value >= 0.0 for value in ratios.values())


def test_freeze_trunk_only_returns_new_parameters() -> None:
    grid, plan, codes, trunk, text = make_case()
    frozen = trainable_parameters(trunk, freeze_trunk=True)
    names = {id(p) for p in frozen}
    assert id(trunk.head.weight) not in names, "the head must stay frozen"
    assert any(id(p) in names for p in trunk.dense.parameters())
    everything = trainable_parameters(trunk, freeze_trunk=False)
    assert len(everything) > len(frozen)


def test_count_kv_tokens_matches_slot_accounting() -> None:
    grid, plan, codes, trunk, text = make_case(frames=4, scales=3)
    total = count_kv_tokens(grid, plan, "ben")
    assert total > 0
    from wavear.slots import ref_slots

    manual = sum(
        sum(grid.cell_tokens(slot.cell[0]) for slot in ref_slots(grid, plan, (k, t), geometry="ben"))
        for t in range(4)
        if not plan.is_i(t)
        for k in range(3)
    )
    assert total == manual


def test_run_writes_metrics_and_updates_parameters(tmp_path) -> None:
    grid, plan, codes, trunk, text = make_case(frames=6, scales=3)
    before = trunk.dense.alpha_s.detach().clone()
    cfg = TrainConfig(steps=4, window=2, lr=1e-2, k_tx_choices=(0, 1), log_every=1)
    history = run(
        trunk,
        codes,
        text,
        plan,
        grid,
        cfg,
        str(tmp_path),
        height=64,
        width=64,
    )
    assert len(history) == 4
    for metrics in history:
        assert metrics["loss"] == metrics["loss"]  # not NaN
        assert metrics["rate_bpp_ideal"] >= 0
        assert metrics["nominal_bits"] >= 0  # k_tx=0 with an all-P window sends 0
        assert set(metrics) >= {"loss", "bit_acc", "nominal_bpp", "tx_tokens"}
        assert "ref_same_ratio_max" in metrics or "gamma_absmax" in metrics

    path = os.path.join(str(tmp_path), "metrics.jsonl")
    lines = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(lines) == 4
    assert not torch.equal(before, trunk.dense.alpha_s.detach()), "gates did not move"


def test_load_images_uses_natural_order(tmp_path) -> None:
    """Vimeo/progvc clips are named im1..im33; lexicographic order is wrong."""
    from PIL import Image
    from wavear.train import _load_images

    for index in (1, 2, 10, 11):
        Image.fromarray(
            torch.full((4, 4, 3), index * 10, dtype=torch.uint8).numpy()
        ).save(os.path.join(str(tmp_path), f"im{index}.png"))
    images = _load_images(str(tmp_path), 4, 4, "cpu")
    assert images.shape == (1, 4, 3, 4, 4)
    values = (images[0, :, 0, 0, 0] * 127.5 + 127.5).round().to(torch.int64)
    assert values.tolist() == [10, 20, 100, 110], values.tolist()


def test_k_tx_curriculum_stages() -> None:
    from wavear.train import TrainConfig, sample_k_tx, stage_choices

    cfg = TrainConfig(k_tx_choices=(2, 4), k_tx_stages=((0.3, (12, 10, 8)), (0.7, (8, 6)), (1.0, (6, 4))))
    assert stage_choices(cfg, 0.0) == (12, 10, 8)
    assert stage_choices(cfg, 0.29) == (12, 10, 8)
    assert stage_choices(cfg, 0.3) == (8, 6)
    assert stage_choices(cfg, 0.95) == (6, 4)
    gen = torch.Generator().manual_seed(0)
    values = {sample_k_tx(cfg, gen, progress=0.0) for _ in range(200)}
    assert values <= {12, 10, 8}
    assert sample_k_tx(TrainConfig(k_tx_choices=(7,)), gen) == 7


def test_parse_k_tx_stages() -> None:
    from wavear.train import parse_k_tx_stages

    assert parse_k_tx_stages(None) == ()
    assert parse_k_tx_stages("") == ()
    got = parse_k_tx_stages("0.7:8,6;0.3:12,10,8")
    assert got == ((0.3, (12, 10, 8)), (0.7, (8, 6)))  # sorted by fraction
    assert parse_k_tx_stages("1.0:6,4") == ((1.0, (6, 4)),)
    import pytest as _pytest

    with _pytest.raises(ValueError):
        parse_k_tx_stages("0.3:")


def test_run_invokes_val_fn_on_cadence(tmp_path) -> None:
    """The 250-step val point must actually run: main() has to hand val_fn to run().

    This was dead code once -- run() was called without val_fn, so a whole 22 h
    run had no held-out number at all.  Keep the wiring covered.
    """
    grid, plan, codes, trunk, text = make_case(frames=6, scales=3)
    cfg = TrainConfig(steps=4, window=2, lr=1e-2, k_tx_choices=(0,), val_every=2)
    calls = []

    def val_fn():
        calls.append(1)
        return {"val_acc": 0.5, "val_loss": 0.3, "val_clips": 1}

    history = run(
        trunk, codes, text, plan, grid, cfg, str(tmp_path),
        height=64, width=64, val_fn=val_fn,
    )
    assert len(calls) == 2, f"val ran {len(calls)} times, expected 2"
    assert "val_acc" in history[1] and "val_acc" not in history[0]
    assert "val_acc" in history[3]
