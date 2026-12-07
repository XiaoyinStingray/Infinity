"""Outer-forward tests: assembly, adapter placement, train/infer equivalence.

The load-bearing test here is ``test_fused_equals_sequential_with_cache``:
training runs a W-frame window as one sequence, inference runs one frame at a
time with a reference cache (D2).  If those two disagree, every probe result
is meaningless, so they are compared with a non-zero gate and a non-trivial
reference geometry.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from wavear.grid import Grid, Scale
from wavear.ip import IPPlan, plan_for_grid
from wavear.layout import VideoLayout
from wavear.model import (
    AdapterStep,
    CellInput,
    adapter_hooks,
    assemble_input,
    cell_hidden,
    install_adapter_hooks,
    run_blocks,
    stack_cells,
)
from wavear.temporal import DenseTemporal, RefRoles, TemporalAdapter

D_VAE = 4
C = 16


class Embed(nn.Module):
    """Stand-in for ``word_embed(norm0_ve(x))`` on ``(B, d, H, W)``."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(D_VAE, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class StubBlock(nn.Module):
    """Token-wise ``sa -> ffn``; the adapter hooks onto ``.sa``."""

    def __init__(self) -> None:
        super().__init__()
        self.sa = nn.Linear(C, C)
        self.ffn = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, C))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.sa(h))


def tiny_grid(frames: int = 3, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def build_case(seed: int = 0):
    torch.manual_seed(seed)
    grid = tiny_grid(frames=3, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    embed = Embed()
    dense = DenseTemporal(num_scales=grid.num_scales, dim=C)
    with torch.no_grad():
        dense.alpha_s.fill_(0.7)
        dense.alpha_l.fill_(-0.4)
        dense.roles.embedding.weight.normal_()

    roles = RefRoles(C)
    with torch.no_grad():
        roles.embedding.weight.normal_()

    adapters = {}
    for layer in (0, 2):
        adapter = TemporalAdapter(dim=C, num_heads=2, max_dt=32, roles=roles)
        with torch.no_grad():
            adapter.gamma.fill_(0.5)
        adapters[layer] = adapter

    blocks = [StubBlock() for _ in range(3)]

    inputs: dict = {}
    for t in range(grid.frames):
        for k in range(grid.num_scales):
            h, w = grid.scale(k).height, grid.scale(k).width
            item = CellInput(extra=torch.zeros(1, 1, C))
            if k > 0:
                item.same = torch.randn(1, D_VAE, h, w)
            if t > 0:
                item.short = torch.randn(1, D_VAE, h, w)
                item.long = torch.randn(1, D_VAE, h, w)
            inputs[(k, t)] = item

    sos = torch.randn(1, 1, C)
    return grid, plan, embed, dense, adapters, blocks, inputs, sos


def test_assemble_input_identity_at_init() -> None:
    torch.manual_seed(0)
    grid = tiny_grid(frames=3, scales=3)
    plan = plan_for_grid(grid, k_tx=1)
    layout = VideoLayout.build(grid, plan)
    embed = Embed()
    dense = DenseTemporal(num_scales=grid.num_scales, dim=C)  # gates stay 0
    inputs = {}
    for cell in layout.ranges:
        k, _ = cell
        h, w = grid.scale(k).height, grid.scale(k).width
        inputs[cell] = CellInput(
            same=None if k == 0 else torch.randn(1, D_VAE, h, w),
            short=None if k == 0 else torch.randn(1, D_VAE, h, w),
        )
    sos = torch.randn(1, 1, C)
    x = assemble_input(layout, dense, inputs, embed=embed, sos=sos)

    assert x.shape == (1, layout.num_tokens, C)
    for cell in layout.ranges:
        sl = layout.token_slice(cell)
        if cell[0] == 0:
            assert torch.equal(x[:, sl], sos), "k=0 slot must be the SOS at init"
        else:
            expected = embed(inputs[cell].same).flatten(2).transpose(1, 2)
            assert torch.equal(x[:, sl], expected), f"cell {cell} is not the frozen input"


def test_assemble_input_rejects_missing_cell() -> None:
    grid = tiny_grid()
    plan = plan_for_grid(grid, k_tx=1)
    layout = VideoLayout.build(grid, plan)
    with pytest.raises(KeyError):
        assemble_input(layout, DenseTemporal(3, C), {}, embed=Embed(), sos=torch.zeros(1, 1, C))


def test_fused_equals_sequential_with_cache() -> None:
    grid, plan, embed, dense, adapters, blocks, inputs, sos = build_case()

    # --- fused: all frames in one sequence -----------------------------
    layout = VideoLayout.build(grid, plan)
    x = assemble_input(layout, dense, inputs, embed=embed, sos=sos)
    step = AdapterStep.for_frames(grid, plan, layout, frames=(1, 2))
    with adapter_hooks(blocks, adapters, step, layout):
        h_fused = run_blocks(x, blocks)

    # --- sequential: one frame at a time, references from the cache ----
    cache: dict = {}
    parts = []
    for t in range(grid.frames):
        frame_layout = VideoLayout.build(grid, plan, frames=(t,))
        frame_inputs = {cell: inputs[cell] for cell in frame_layout.ranges}
        x_t = assemble_input(frame_layout, dense, frame_inputs, embed=embed, sos=sos)
        step_t = AdapterStep.for_frames(
            grid, plan, frame_layout, frames=(t,), cache=cache
        )
        with adapter_hooks(blocks, adapters, step_t, frame_layout):
            parts.append(run_blocks(x_t, blocks))
    h_seq = torch.cat(parts, dim=1)

    assert h_fused.shape == h_seq.shape
    assert torch.allclose(h_fused, h_seq, atol=1e-6), (
        "fused multi-frame forward must match per-frame inference with a cache; "
        f"max diff {(h_fused - h_seq).abs().max().item():.3e}"
    )
    # the cache really was used for the cross-frame references
    assert cache, "sequential pass did not fill the reference cache"


def test_adapter_reads_pre_adapter_hidden() -> None:
    grid, plan, embed, dense, adapters, blocks, inputs, sos = build_case()
    layout = VideoLayout.build(grid, plan)
    x = assemble_input(layout, dense, inputs, embed=embed, sos=sos)
    step = AdapterStep.for_frames(grid, plan, layout, frames=(1, 2))
    cache: dict = {}
    step.cache = cache
    with adapter_hooks(blocks, adapters, step, layout):
        run_blocks(x, blocks)

    # capture layer 0's post-SA hidden with no adapter at all
    recorded: dict = {}

    def record(module, inputs, output):  # noqa: ANN001
        recorded["layer0"] = output.detach()

    handle = blocks[0].sa.register_forward_hook(record)
    with adapter_hooks(blocks, {}, AdapterStep((), {}), layout):
        run_blocks(x, blocks)
    handle.remove()

    for cell, hidden in cache[0].items():
        assert torch.equal(hidden, recorded["layer0"][:, layout.token_slice(cell)]), (
            f"cached reference for {cell} is not the pre-adapter hidden"
        )


def test_hooks_are_removed_after_the_context() -> None:
    grid, plan, embed, dense, adapters, blocks, inputs, sos = build_case()
    layout = VideoLayout.build(grid, plan)
    x = assemble_input(layout, dense, inputs, embed=embed, sos=sos)

    with adapter_hooks(blocks, adapters, AdapterStep((), {}), layout):
        inside = run_blocks(x, blocks)
    with adapter_hooks(blocks, {}, AdapterStep((), {}), layout):
        outside = run_blocks(x, blocks)

    assert torch.allclose(inside, outside)
    for block in blocks:
        assert not block.sa._forward_hooks, "adapter hook leaked"


def test_install_returns_handles_and_cell_slices_align() -> None:
    grid, plan, embed, dense, adapters, blocks, inputs, sos = build_case()
    layout = VideoLayout.build(grid, plan)
    x = assemble_input(layout, dense, inputs, embed=embed, sos=sos)
    step = AdapterStep.for_frames(grid, plan, layout, frames=(1,))
    handles = install_adapter_hooks(blocks, adapters, step, layout)
    assert len(handles) == len(adapters)
    for handle in handles:
        handle.remove()

    cells = [(0, 1), (1, 1)]
    stacked = stack_cells(x, layout, cells)
    assert stacked.shape[1] == sum(grid.cell_tokens(k) for k, _ in cells)
    assert torch.equal(cell_hidden(x, layout, cells[0]), x[:, layout.token_slice(cells[0])])


def test_reference_outside_the_window_requires_the_prefix_cache() -> None:
    """D2: the window's refs to frames before it must come from the cache."""
    from wavear.model import AdapterStep, apply_adapters
    from wavear.slots import ref_slots
    from wavear.temporal import TemporalAdapter

    grid, plan, embed, dense, adapters, blocks, inputs, sos = build_case()
    window = (2,)  # a P frame whose short ref (1) and long ref (0) are outside
    layout = VideoLayout.build(grid, plan, frames=window)
    adapter = TemporalAdapter(dim=C, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)  # otherwise gamma=0 makes the adapter a no-op
    adapters = {0: adapter}
    step = AdapterStep.for_frames(grid, plan, layout, window)
    h = torch.randn(1, layout.num_tokens, C)

    with pytest.raises(KeyError, match="prefix"):
        apply_adapters(0, h, step, adapters, layout)

    cache: dict = {0: {}}
    for k in range(grid.num_scales):
        for slot in ref_slots(grid, plan, (k, window[0])):
            cache[0].setdefault(slot.cell, torch.zeros(1, grid.cell_tokens(slot.cell[0]), C))
    step.cache = cache
    out = apply_adapters(0, h, step, adapters, layout)
    assert out.shape == h.shape
    assert not torch.equal(out, h), "with a cache the adapter must actually run"


def test_checkpointed_blocks_match_and_backward() -> None:
    """720p needs per-block checkpointing; it must not change the result."""
    from wavear.model import run_blocks

    torch.manual_seed(0)
    blocks = [nn.Linear(C, C) for _ in range(4)]
    for block in blocks:
        nn.init.normal_(block.weight, std=0.1)
    x = torch.randn(1, 6, C, requires_grad=True)

    plain = run_blocks(x, blocks)
    x2 = x.detach().clone().requires_grad_(True)
    ckpt = run_blocks(x2, blocks, checkpoint_blocks=True)
    assert torch.allclose(plain, ckpt, atol=1e-6)

    plain.sum().backward()
    ckpt.sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-6)


def test_per_frame_cache_keeps_the_chain_rule() -> None:
    """Frame-by-frame windows must backprop through the cache (D2)."""
    from wavear.model import AdapterStep, apply_adapters
    from wavear.temporal import TemporalAdapter

    grid = Grid(scales=(Scale(0, 1, 1), Scale(1, 2, 2)), frames=5)
    plan = IPPlan(frames=5, num_scales=2, k_tx=0)  # one GOP: t=0 is I
    adapter = TemporalAdapter(dim=8, num_heads=2, max_dt=32)
    with torch.no_grad():
        adapter.gamma.fill_(0.5)
    adapters = {0: adapter}
    # the I frame is the long ref of every P frame; it sits outside the window
    cache: dict = {
        0: {(k, t): torch.zeros(1, grid.cell_tokens(k), 8) for k in range(2) for t in (0, 1)}
    }  # frames 0-1 are the prefix (detached), like build_prefix_cache produces

    layout2 = VideoLayout.build(grid, plan, (2,))
    h2 = torch.randn(1, layout2.num_tokens, 8, requires_grad=True)
    step2 = AdapterStep.for_frames(grid, plan, layout2, (2,), cache=cache)
    step2.capture_detach = False
    apply_adapters(0, h2, step2, adapters, layout2)
    assert (2, 2) in cache[0], "frame 2's hidden was not captured"

    layout3 = VideoLayout.build(grid, plan, (3,))
    h3 = torch.randn(1, layout3.num_tokens, 8, requires_grad=True)
    step3 = AdapterStep.for_frames(grid, plan, layout3, (3,), cache=cache)
    out3 = apply_adapters(0, h3, step3, adapters, layout3)
    out3.sum().backward()
    assert h2.grad is not None, "cache detached the window's graph"
    assert h2.grad.abs().sum() > 0
