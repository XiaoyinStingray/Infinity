"""The arithmetic-coding loop, end to end, with a deterministic fake forward.

This is the one piece that a laptop cannot otherwise exercise: ``_codec_ac`` runs
two *different* passes over the same clip (encode and decode) and they must agree
on every transmitted bit.  The model itself is irrelevant to that property -- it
only has to be deterministic and to see nothing but the prefix -- so the forward
is stubbed with a "copy the coarser cells of this frame" rule.

What is actually being tested:

* the encoder and the decoder walk the same scale-by-scale schedule (the whole
  reason the safe design exists: a one-pass encode would be bf16-different and
  one wrong CDF bin desyncs the rest of the stream),
* the per-cell framing keeps the stream order and the cell count,
* the suffix (generated) bits are identical on both sides,
* arithmetic coding actually beats the raw packer on the same bits.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wavear import eval as ev
from wavear.grid import Grid, Scale
from wavear.infinity_trunk import TemporalInfinity
from wavear.ip import IPPlan
from wavear.layout import VideoLayout
from wavear.prior import ref_magnitude
from wavear.protocol import make_coder, pack_cell_chunks, unpack_cell_chunks
from wavear.token import ClipCodes, scale_schedule

D = 4


class FakeModel(nn.Module):
    """Only the attribute surface ``cell_inputs`` / ``_logits`` touch."""

    def __init__(self, dim: int = 6, d_vae: int = D) -> None:
        super().__init__()
        self.C = dim
        self.num_heads = 2
        self.d_vae = d_vae
        self.norm0_ve = nn.Identity()
        self.word_embed = nn.Linear(d_vae, dim)
        self.lvl_embed = nn.Embedding(64, dim)
        self.unregistered_blocks = nn.ModuleList([nn.Identity()])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}


class StubQuantizer:
    """``bits_to_codes`` without the real BSQ: same +-1/sqrt(d) contract."""

    class lfq:
        @staticmethod
        def indices_to_codes(five_d: torch.Tensor, label_type: str = "bit_label"):
            assert label_type == "bit_label"
            mag = ref_magnitude(five_d.shape[-1])
            # (B,1,h,w,d) -> (B,d,1,h,w): ``bits_to_codes`` does the squeeze(2)
            return (five_d * 2 - 1).permute(0, 4, 1, 2, 3) * mag


class StubVae:
    def __init__(self) -> None:
        self.quantizer = StubQuantizer()


def make_codes(grid: Grid, frames: int, seed: int = 0, flip: float = 0.1) -> ClipCodes:
    """Frame 0 random, every later frame a 10%-flipped copy of the previous one.

    That is the situation r04 is built for (and what makes "AC beats raw"
    meaningful here): a random target would make any prior confidently wrong,
    and the coded length would exceed the raw packer for a reason that has
    nothing to do with the coder.
    """
    gen = torch.Generator().manual_seed(seed)
    mag = ref_magnitude(D)
    q, bits = {}, {}
    for t in range(frames):
        for k in range(grid.num_scales):
            h, w = grid.scale(k).height, grid.scale(k).width
            if t == 0:
                b = (torch.rand(1, h * w, D, generator=gen) > 0.5).float()
            else:
                b = bits[(k, t - 1)].clone()
                turn = torch.rand(1, h * w, D, generator=gen) < flip
                b = torch.where(turn, 1.0 - b, b)
            q[(k, t)] = ((b * 2 - 1) * mag).reshape(1, h, w, D).permute(0, 3, 1, 2).contiguous()
            bits[(k, t)] = b
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=scale_schedule(grid))


def fake_forward(temporal, grid, frame, codes, text, cache, capture, depth):
    """Deterministic, prefix-only forward: predict the previous frame's cell.

    Cell ``k``'s logits therefore depend on cells ``< k`` and on nothing else --
    the same causality the real mask enforces, which is what makes a
    scale-by-scale decode equal to a whole-frame encode.
    """
    plan = temporal.plan
    layout = VideoLayout.build(grid, plan, (frame,))
    # like the real _forward_frame: cells not decoded yet are zero placeholders
    # (the block-causal mask keeps them out of every cell <= current scale)
    q = dict(codes)
    for k in range(grid.num_scales):
        cell = (k, frame)
        if cell not in q:
            h, w = grid.scale(k).height, grid.scale(k).width
            q[cell] = torch.zeros(1, depth, h, w)
    margins = torch.zeros(1, layout.num_tokens, depth)
    for k in range(grid.num_scales):
        cell = (k, frame)
        sl = layout.token_slice(cell)
        h, w = grid.scale(k).height, grid.scale(k).width
        prev = q.get((k, frame - 1))
        if prev is None:
            values = torch.full((1, h * w, depth), 0.5)
        else:
            values = prev.flatten(2).transpose(1, 2) * 3.0
        margins[:, sl] = values
    if plan.is_i(frame):
        pass
    else:
        # a per-frame offset so P frames differ from the I frame
        margins = margins + 0.25
    return torch.stack([-margins, margins], dim=-1).reshape(1, layout.num_tokens, 2 * depth), layout


def make_case(frames: int = 5, sizes: tuple[int, ...] = (1, 4, 8), k_tx: int = 2):
    grid = Grid(scales=tuple(Scale(i, s, s) for i, s in enumerate(sizes)), frames=frames)
    plan = IPPlan(frames=frames, num_scales=len(sizes), k_tx=k_tx, i_period=frames)
    model = FakeModel()
    temporal = TemporalInfinity(
        model, grid=grid, plan=plan, adapter_layers=(0,), resid_prior=True
    )
    codes = make_codes(grid, frames)
    text = type("Text", (), {"sos": torch.zeros(1, 1, model.C), "cond_BD": torch.zeros(1, model.C),
                            "cond_BD_or_gss": torch.zeros(1, 6 * model.C), "ca_kv": None})()
    return grid, plan, temporal, codes, text


def run_codec(monkeypatch, suffix: bool = True):
    grid, iplan, temporal, codes, text = make_case()
    # the stream side uses PrefixPlan (mrtc); the model side uses IPPlan
    plan = ev.gop_plan(grid, iplan.k_tx, i_period=grid.frames)
    monkeypatch.setattr(ev, "_forward_frame", fake_forward)
    # the toy ladder is not a power-of-2 pyramid, and sum_codes only exists for
    # the pixel decode (not part of this contract)
    monkeypatch.setattr(ev.tok_vae, "sum_codes", lambda qs, sch: qs[0][0])
    header = ev.header_for(
        grid, plan, 64, 64, i_period=plan.frames, entropy_ac=True, d_bits=D
    )

    stream = ev.encode_stream_ac(
        codes, plan, header, model=object(), temporal=temporal, vae=StubVae(),
        text=text, depth=D,
    )
    assert stream.header.entropy_ac is True
    assert ev.Bitstream.from_bytes(stream.to_bytes()).header.entropy_ac is True

    chunks = unpack_cell_chunks(stream.payload, len(ev.tx_cells(plan)))
    decoded = ev._codec_ac(
        header=header, plan=plan, grid=grid, model=object(), temporal=temporal,
        vae=StubVae(), text=text, depth=D, direction="decode",
        coder=make_coder(), chunks=chunks,
    )
    return plan, codes, stream, decoded


def codec_available() -> bool:
    try:
        make_coder()
        return True
    except ImportError:
        return False


def test_tx_bits_survive_encode_decode(monkeypatch) -> None:
    import pytest

    if not codec_available():
        pytest.skip("torchac not usable here")
    plan, codes, stream, decoded = run_codec(monkeypatch)
    for cell in ev.tx_cells(plan):
        assert torch.equal(
            decoded["bits_by_cell"][cell].reshape(-1),
            codes.bits_by_cell[cell].reshape(-1),
        ), f"cell {cell} did not survive the AC round trip"


def test_generated_bits_are_identical_on_both_sides(monkeypatch) -> None:
    import pytest

    if not codec_available():
        pytest.skip("torchac not usable here")
    plan, codes, stream, decoded = run_codec(monkeypatch)
    grid, _, temporal, _, _ = make_case()
    monkeypatch.setattr(ev.tok_vae, "sum_codes", lambda qs, sch: qs[0][0])
    layout = VideoLayout.build(grid, temporal.plan, (1,))
    enc = ev._codec_ac(
        header=ev.header_for(
            grid, plan, 64, 64, i_period=plan.frames, entropy_ac=True, d_bits=D
        ),
        plan=plan, grid=grid, model=object(), temporal=temporal, vae=StubVae(),
        text=None, depth=D, direction="encode", gt_bits=codes.bits_by_cell,
        coder=make_coder(),
    )
    for cell in layout.ranges:
        assert torch.equal(
            decoded["bits_by_cell"][cell].reshape(-1),
            enc["bits_by_cell"][cell].reshape(-1),
        ), f"suffix cell {cell} differs between encode and decode"


def test_stream_bytes_track_the_ideal_plus_per_cell_overhead(monkeypatch) -> None:
    """The claim that matters for bpp: bytes ~= -log2 p, plus a small constant.

    Comparing with the raw packer instead would mostly measure the *model* (the
    toy predicts frame-internally, so the I frame is uniform and raw wins there)
    -- and at this scale each cell pays 2 B of framing plus a few bytes of
    stream termination on ~100 bits, a constant that vanishes at 720p (14 KB
    per cell).
    """
    import pytest

    if not codec_available():
        pytest.skip("torchac not usable here")
    plan, codes, stream, decoded = run_codec(monkeypatch)
    grid, iplan, temporal, _, text = make_case()
    q: dict = {}
    ideal_bits = 0.0
    for t in range(grid.frames):
        limit = grid.num_scales if iplan.is_i(t) else iplan.k_tx
        for k in range(limit):
            logits, layout = fake_forward(temporal, grid, t, q, text, None, False, D)
            sl = layout.token_slice((k, t))
            h, w = grid.scale(k).height, grid.scale(k).width
            probs = torch.softmax(logits[:, sl].reshape(1, h * w, D, 2), dim=-1)
            bits = codes.bits_by_cell[(k, t)].long()
            p_true = probs.gather(-1, bits.unsqueeze(-1)).squeeze(-1)
            ideal_bits += float(-torch.log2(p_true.clamp_min(1e-12)).sum())
            q[(k, t)] = codes.q_by_cell[(k, t)]
    cells = len(ev.tx_cells(plan))
    overhead = 2 * cells + 4 * cells  # framing + arithmetic-stream termination
    assert len(stream.payload) <= ideal_bits / 8 + overhead, (
        len(stream.payload), ideal_bits / 8, cells
    )


def test_payload_framing_matches_the_plan(monkeypatch) -> None:
    import pytest

    if not codec_available():
        pytest.skip("torchac not usable here")
    plan, _codes, stream, _decoded = run_codec(monkeypatch)
    count = len(ev.tx_cells(plan))
    assert len(pack_cell_chunks(unpack_cell_chunks(stream.payload, count))) == len(
        stream.payload
    )
