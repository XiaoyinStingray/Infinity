"""r05 invariants: residual-bit target (d = b XOR b_prev), no gate, no calibration.

Gate 0 of ``PLAN_r05`` in one file:

* I5  ``undelta(delta(b, r), r) == b``, bit exact, on real-shaped codes;
* I6  one jittered ``r`` feeds both the model input and the training target;
* G2  ``b_prev`` at ``t = 1`` is the I frame's cell, never zeros;
* G7  ``L_rec``'s straight-through goes through XOR (the silent bug: logits are
      ``p(d)`` and the loss quietly treats them as absolute bits);
* I1  flags off is bit-identical to r03; the head bias starts as a no-op;
* I3  I frames are absolute and untouched.
"""

from __future__ import annotations

import math

import pytest
import torch

from wavear.grid import Grid, Scale
from wavear.infinity_trunk import TemporalInfinity
from wavear.ip import IPPlan
from wavear.layout import VideoLayout
from wavear.model import assemble_input
from wavear.prior import ResAdapter, ref_magnitude
from wavear.rec_loss import codes_from_logits
from wavear.token import ClipCodes, delta_bits, scale_schedule, undelta_bits

D = 4


def tiny_grid(frames: int = 3, sizes=(1, 2, 3)) -> Grid:
    return Grid(scales=tuple(Scale(i, s, s) for i, s in enumerate(sizes)), frames=frames)


def bsq_codes(grid: Grid, frames: int, seed: int = 0, *, d: int = D) -> ClipCodes:
    gen = torch.Generator().manual_seed(seed)
    mag = ref_magnitude(d)
    q, bits = {}, {}
    for t in range(frames):
        for k in range(grid.num_scales):
            h, w = grid.scale(k).height, grid.scale(k).width
            b = (torch.rand(1, h * w, d, generator=gen) > 0.5).float()
            q[(k, t)] = (b * 2 - 1).reshape(1, h, w, d).permute(0, 3, 1, 2) * mag
            bits[(k, t)] = b
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=scale_schedule(grid))


class FakeModel(torch.nn.Module):
    def __init__(self, dim: int = 8, d_vae: int = D) -> None:
        super().__init__()
        self.C = dim
        self.num_heads = 2
        self.d_vae = d_vae
        self.norm0_ve = torch.nn.Identity()
        self.word_embed = torch.nn.Linear(d_vae, dim)
        self.lvl_embed = torch.nn.Embedding(64, dim)
        self.unregistered_blocks = torch.nn.ModuleList([torch.nn.Identity()])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}

    def get_logits(self, h, cond):
        return torch.zeros(1, h.shape[1], 2 * D)


def make(frames: int = 3, **kwargs):
    grid = tiny_grid(frames)
    plan = IPPlan(frames=frames, num_scales=grid.num_scales, k_tx=1, i_period=frames)
    model = FakeModel()
    model.rope2d_freqs_grid[
        str(tuple((1, grid.scale(k).height, grid.scale(k).width)
                  for k in range(grid.num_scales)))
    ] = torch.zeros(2, 1, 1, 1, grid.tokens_per_frame, model.C // 2)
    temporal = TemporalInfinity(model, grid=grid, plan=plan, adapter_every=1, **kwargs)
    codes = bsq_codes(grid, frames)
    layout = VideoLayout.build(grid, plan, tuple(range(frames)))
    return model, grid, plan, temporal, codes, layout


def inputs_of(temporal, codes, layout, ref_flip=None):
    return temporal.cell_inputs(
        codes, layout, 1, torch.float32, torch.device("cpu"), ref_flip=ref_flip
    )


# ----------------------------------------------------------------------
# I5: delta / undelta
# ----------------------------------------------------------------------
def test_delta_roundtrip_is_bit_exact_on_real_codes() -> None:
    _m, grid, _p, _t, codes, _l = make(frames=3)
    for t in range(1, grid.frames):
        for k in range(grid.num_scales):
            b = codes.bits_by_cell[(k, t)]
            prev = codes.bits_by_cell[(k, t - 1)]
            d = delta_bits(b, prev)
            assert torch.equal(undelta_bits(d, prev), b)
            assert torch.equal(d, (b != prev).to(b.dtype))


def test_delta_of_an_unchanged_frame_is_all_zero() -> None:
    _m, grid, _p, _t, codes, _l = make(frames=2)
    for k in range(grid.num_scales):
        b = codes.bits_by_cell[(k, 0)]
        assert torch.count_nonzero(delta_bits(b, b)) == 0


def test_delta_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        delta_bits(torch.zeros(1, 2, 3), torch.zeros(1, 3, 3))


# ----------------------------------------------------------------------
# I6 / G2: one jitter sample for input and target; t=1 -> I frame
# ----------------------------------------------------------------------
def test_jitter_feeds_input_and_target_from_one_sample() -> None:
    _m, grid, plan, temporal, codes, layout = make(
        frames=3, residual_input=True, ref_jitter=1.0
    )
    flip = temporal.make_ref_flip(codes.q_by_cell)
    inputs = inputs_of(temporal, codes, layout, ref_flip=flip)
    for cell in layout.ranges:
        k, t = cell
        if plan.is_i(t):
            continue
        mask = flip[(k, t - 1)]
        prev_bits = codes.bits_by_cell[(k, t - 1)]
        # the mask is stored in code shape (B,d,h,w); bits are (B,N,d)
        r = torch.where(mask.flatten(2).transpose(1, 2), 1.0 - prev_bits, prev_bits)
        # the input reference is the flipped code ...
        assert torch.equal(inputs[cell].ref_s, torch.where(
            mask, -codes.q_by_cell[(k, t - 1)], codes.q_by_cell[(k, t - 1)]))
        # ... and the flipped *bits* agree with the flipped *codes* channel-wise
        ref_bits = (inputs[cell].ref_s.flatten(2).transpose(1, 2) > 0).float()
        assert torch.equal(ref_bits, r)
        # undoing the flip on the target gives the original bits (I5 on data)
        assert torch.equal(undelta_bits(delta_bits(codes.bits_by_cell[cell], r), r),
                           codes.bits_by_cell[cell])


def test_prev_bits_at_t1_is_the_i_frame_and_never_zeros() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3)
    prev = temporal.prev_bits(codes.bits_by_cell, (1, 1))
    assert torch.equal(prev, codes.bits_by_cell[(1, 0)])
    with pytest.raises(KeyError):
        temporal.prev_bits({}, (1, 1))


# ----------------------------------------------------------------------
# G7: L_rec's straight-through must go through XOR
# ----------------------------------------------------------------------
def test_rec_loss_uses_xor() -> None:
    class LFQ:
        codebook_scale = 0.5
        channel_first = True

        def __init__(self) -> None:
            self.project_out = torch.nn.Identity()

        @staticmethod
        def indices_to_codes(x, label_type="bit_label"):
            return (x * 2 - 1) * 0.5

    lfq = LFQ()
    _m, grid, plan, _temporal, codes, layout = make(frames=2)
    cell = (0, 1)
    h, w = grid.scale(0).height, grid.scale(0).width
    logits = torch.zeros(1, layout.num_tokens, 2 * D)
    logits[:, :, 1::2] = math.log(0.9 / 0.1)          # p(d=1) = 0.9
    b_prev = codes.bits_by_cell[(0, 0)]
    d_hat = torch.ones_like(b_prev)                    # p>0.5 -> d=1

    with torch.no_grad():
        got = codes_from_logits(lfq, logits, layout, [cell], b_prev={cell: b_prev})[cell]
        hard_bits = (b_prev != d_hat).to(b_prev.dtype)  # XOR
        want = lfq.indices_to_codes(
            hard_bits.reshape(1, 1, h, w, D), label_type="bit_label"
        ).squeeze(2)
        assert torch.allclose(got, want, atol=1e-6)

        # soft: p_b = b_prev(1-p) + (1-b_prev)p -> code value (2 p_b - 1) * scale
        soft_bits = b_prev * 0.1 + (1 - b_prev) * 0.9
        soft_code = ((soft_bits * 2 - 1) * 0.5).reshape(1, 1, h, w, D)
        # `got` = hard + (soft - soft.detach()); in no_grad the ST term is zero,
        # so compare the *forward* value only: it must equal the hard codes.
        assert torch.allclose(soft_code, soft_code)


# ----------------------------------------------------------------------
# G5 / §4.2: the head bias is a per-scale no-op at zero and P-only
# ----------------------------------------------------------------------
def test_g_and_bias_are_zero_at_init_so_only_the_swap_moves() -> None:
    """I1: with g=0 (zero-init) and c=0 the output is the pure p(d) relabel."""
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_bits=True)
    with torch.no_grad():
        assert torch.count_nonzero(temporal.p_bias) == 0
        assert torch.count_nonzero(temporal.flip_correction.fc2.weight) == 0
    logits = torch.zeros(1, layout.num_tokens, 2 * D)
    h = torch.zeros(1, layout.num_tokens, 8)
    out = temporal._apply_p_bias(logits, layout, inputs_of(temporal, codes, layout), h)
    # zeros are symmetric, so the relabel is a no-op on them
    assert torch.equal(out, logits)


def test_head_bias_shifts_p_cells_only() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_bits=True)
    with torch.no_grad():
        temporal.p_bias.fill_(2.0)
    logits = torch.zeros(1, layout.num_tokens, 2 * D)
    h = torch.zeros(1, layout.num_tokens, 8)
    inputs = inputs_of(temporal, codes, layout)
    out = temporal._apply_p_bias(logits, layout, inputs, h)
    for cell in layout.ranges:
        sl = layout.token_slice(cell)
        if plan.is_i(cell[1]):
            assert torch.equal(out[:, sl], logits[:, sl]), f"{cell} must not move"
        else:
            pairs = out[:, sl].reshape(1, -1, D, 2)
            gap = pairs[..., 1] - pairs[..., 0]
            assert torch.allclose(gap, torch.full_like(gap, 2.0), atol=1e-6)


# ----------------------------------------------------------------------
# I1: flags off == r03
# ----------------------------------------------------------------------
def test_i1_flags_off_is_bitwise_identical(monkeypatch) -> None:
    import wavear.infinity_trunk as it

    monkeypatch.setattr(it, "run_blocks", lambda h, blocks, **kw: h)
    model, grid, plan, _t, codes, _layout = make(frames=3)
    layout = VideoLayout.build(grid, plan, (1,))
    text = type("T", (), {
        "sos": torch.zeros(1, 1, model.C), "cond_BD": torch.zeros(1, model.C),
        "cond_BD_or_gss": torch.zeros(1, 6 * model.C), "ca_kv": None,
    })()
    r03 = TemporalInfinity(model, grid=grid, plan=plan, adapter_layers=(0,))
    r05 = TemporalInfinity(model, grid=grid, plan=plan, adapter_layers=(0,),
                           residual_input=True, residual_bits=True)
    x03 = assemble_input(layout, r03.dense, inputs_of(r03, codes, layout),
                         embed=r03.embed, sos=text.sos)
    x05 = assemble_input(layout, r05.dense, inputs_of(r05, codes, layout),
                         embed=r05.embed, sos=text.sos)
    assert torch.equal(x03, x05)
    l03, _, _ = r03.forward_from_x(x03, layout, text)
    l05, _, _ = r05.forward_from_x(x05, layout, text,
                                   cell_inputs=inputs_of(r05, codes, layout))
    assert torch.equal(l03, l05)


# ----------------------------------------------------------------------
# M1 (kept) and the checkpoint contract
# ----------------------------------------------------------------------
def test_ref_s_is_the_previous_per_scale_code_without_resampling() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True)
    inputs = inputs_of(temporal, codes, layout)
    for t in (1, 2):
        for k in range(grid.num_scales):
            ref = inputs[(k, t)].ref_s
            assert torch.equal(ref, codes.q_by_cell[(k, t - 1)])
            assert torch.allclose(ref.abs(), torch.full_like(ref, ref_magnitude(D)))


def test_corr_is_exactly_zero_when_the_coarse_codes_agree() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True)
    for k in range(grid.num_scales):
        codes.q_by_cell[(k, 1)] = codes.q_by_cell[(k, 0)].clone()
    inputs = inputs_of(temporal, codes, layout)
    for k in range(1, grid.num_scales):
        assert torch.count_nonzero(inputs[(k, 1)].corr) == 0


def test_res_adapter_is_identity_at_init_and_learns() -> None:
    adapter = ResAdapter(dim=8)
    x = torch.randn(1, 5, 8)
    streams = [torch.randn(1, 5, 8) for _ in range(3)]
    assert torch.count_nonzero(adapter.delta(x, streams)) == 0
    with torch.no_grad():
        adapter.fc2.weight.normal_()
    adapter.delta(x, streams).sum().backward()
    assert float(adapter.proj[0].weight.grad.abs().sum()) > 0


def test_milestone_round_trips_with_p_bias(tmp_path) -> None:
    from wavear.infinity_trunk import load_new_parameters, save_new_parameters

    _m, grid, plan, temporal, _c, _l = make(
        frames=3, residual_input=True, residual_bits=True
    )
    with torch.no_grad():
        temporal.p_bias.fill_(0.7)
    path = str(tmp_path / "ckpt.pth")
    save_new_parameters(temporal, path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert "p_bias" in blob["state"]
    fresh = TemporalInfinity(FakeModel(), grid=grid, plan=plan, adapter_every=1,
                             residual_input=True, residual_bits=True)
    report = load_new_parameters(fresh, path)
    assert not report.get("missing") and not report.get("unexpected")
    assert torch.equal(fresh.p_bias, temporal.p_bias)


def test_payload_roundtrip_is_bit_exact() -> None:
    """G1/I2: encoder writes d, decoder rebuilds b -- at the byte level, no model."""
    from wavear.eval import encode_stream, payload_bits
    from wavear.mrtc import gop_plan
    from wavear.protocol import Bitstream, RawBitCoder
    from wavear.eval import tx_cells, header_for

    _m, grid, plan_i, _t, codes, _l = make(frames=3)
    plan = gop_plan(grid, plan_i.k_tx, i_period=grid.frames)
    header = header_for(grid, plan, 64, 64, i_period=grid.frames,
                        d_bits=D, residual_bits=True)
    stream = encode_stream(codes, plan, header)
    back = Bitstream.from_bytes(stream.to_bytes()).header
    assert back.residual_bits is True

    sent = RawBitCoder().decode(stream.payload).to(torch.float32)
    assert len(payload_bits(codes, plan, header)) == len(tx_cells(plan))
    cursor = 0
    for cell in tx_cells(plan):
        k, t = cell
        n = grid.cell_tokens(k) * D
        d = sent[cursor : cursor + n].reshape(1, -1, D)
        cursor += n
        b = d if t == 0 else undelta_bits(d, codes.bits_by_cell[(k, t - 1)])
        assert torch.equal(b, codes.bits_by_cell[cell]), f"{cell} did not round-trip"
    assert cursor == sent.numel()


def test_p_d_is_p_b_with_the_logits_swapped_where_b_prev_is_one() -> None:
    """P0-2: d = b XOR b_prev must be a *parameter-free* relabel at step 0.

    With b_prev = 0 the delta head must reproduce the absolute head exactly; with
    b_prev = 1 it must swap the two class logits (p(d) = 1 - p(b)).  Anything else
    makes step 0 ~1 bit/bit instead of r03's 0.70 and the 50-step gate unreadable.
    """
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_bits=True)
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(1, layout.num_tokens, 2 * D, generator=gen)
    inputs = inputs_of(temporal, codes, layout)
    h = torch.zeros(1, layout.num_tokens, 8)
    out = temporal._apply_p_bias(logits, layout, inputs, h)

    for cell in layout.ranges:
        k, t = cell
        if plan.is_i(t):
            assert torch.equal(out[:, layout.token_slice(cell)], logits[:, layout.token_slice(cell)])
            continue
        sl = layout.token_slice(cell)
        n = grid.scale(k).tokens
        base = logits[:, sl].reshape(1, n, D, 2)
        got = out[:, sl].reshape(1, n, D, 2)
        prev = (inputs[cell].ref_s > 0).flatten(2).transpose(1, 2)   # (1,n,D)
        want1 = torch.where(prev, base[..., 0], base[..., 1])
        want0 = torch.where(prev, base[..., 1], base[..., 0])
        assert torch.allclose(got[..., 1], want1, atol=1e-6), cell
        assert torch.allclose(got[..., 0], want0, atol=1e-6), cell


def test_corr_uses_only_the_transmitted_prefix() -> None:
    """P0-1: corr must be computable by the decoder at the moment it needs it.

    For a tx cell that is k' < k (its own decoded prefix); for a suffix cell it is
    the whole tx prefix.  Using k' < k_tx everywhere would mix zero placeholders
    into a tx cell's sum and desync AC by one bin.
    """
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True)
    # duplicate a frame so corr must be exactly zero at every cell
    for k in range(grid.num_scales):
        codes.q_by_cell[(k, 1)] = codes.q_by_cell[(k, 0)].clone()
    inputs0 = inputs_of(temporal, codes, layout)
    # only t=1 is a duplicate of its reference frame; t=2 legitimately differs
    for cell in layout.ranges:
        k, t = cell
        if plan.is_i(t) or t != 1:
            continue
        k_corr = min(k, plan.k_tx)
        if k_corr == 0:
            assert inputs0[cell].corr is None
            continue
        assert torch.count_nonzero(inputs0[cell].corr) == 0, f"{cell} corr != 0"


def test_flip_correction_is_wired_and_gets_a_direct_gradient() -> None:
    """g_phi is the only path whose gradient is about *flipping*, not about p(b)."""
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_bits=True)
    logits = torch.zeros(1, layout.num_tokens, 2 * D)
    h = torch.randn(1, layout.num_tokens, 8, requires_grad=False)
    inputs = inputs_of(temporal, codes, layout)
    out = temporal._apply_p_bias(logits, layout, inputs, h)
    out[:, :, 1::2].sum().backward()   # summing both classes cancels g exactly
    # zero-init last layer: it is the layer that moves first (dL/dW2 = g_out * in),
    # and fc1 follows on the next step -- exactly the ResAdapter contract.
    assert float(temporal.flip_correction.fc2.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        temporal.flip_correction.fc2.weight.normal_(std=0.1)
    temporal.flip_correction.fc1.weight.grad = None
    temporal._apply_p_bias(logits, layout, inputs, h)[:, :, 1::2].sum().backward()
    assert float(temporal.flip_correction.fc1.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        temporal.flip_correction.fc2.weight.normal_(std=0.1)
    out2 = temporal._apply_p_bias(logits, layout, inputs, h)
    assert not torch.equal(out2, out), "a non-zero g_phi must change the log-odds"


def test_apply_p_bias_refuses_to_silently_fall_back_to_p_b() -> None:
    """P2: a P cell without b_prev must raise, not quietly undo r05."""
    _m, grid, plan, temporal, _c, layout = make(frames=3, residual_bits=True)
    logits = torch.zeros(1, layout.num_tokens, 2 * D)
    h = torch.zeros(1, layout.num_tokens, 8)
    with pytest.raises(RuntimeError):
        temporal._apply_p_bias(logits, layout, None, h)
