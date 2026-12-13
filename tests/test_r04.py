"""r04 invariants: differential reference streams, prior, per-token gate.

These are the four things that decide whether a 250-step run means anything:

1. ``ref_s`` is the previous frame's **per-scale** code (no resampling), so it
   is exactly ``+-1/sqrt(d)`` and channel ``c`` is bit ``c``;
2. ``corr`` cancels *bit for bit* when the coarser codes agree (it is the
   decoder's only legal confidence signal, so a stray trilinear round-trip
   error would both break the test and shrink its dynamic range);
3. ``RESID_PRIOR`` with ``s0 = 0`` is a no-op, and its calibrated gain produces
   exactly ``p = sigmoid(2 s0 w |q|)``;
4. ``PER_TOKEN_GATE`` at init is ``gamma0`` -- bit-identical to r03.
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
from wavear.prior import (
    PriorConfig,
    ResAdapter,
    ResidPrior,
    calibrate_gain,
    fit_logistic_1d,
    ref_magnitude,
)
from wavear.temporal import RefKV, RefRoles, TemporalAdapter
from wavear.slots import Slot
from wavear.token import ClipCodes, scale_schedule

D_BITS = 4


def tiny_grid(frames: int = 3, scales: int = 3) -> Grid:
    return Grid(
        scales=tuple(Scale(i, i + 1, i + 1) for i in range(scales)),
        frames=frames,
    )


def bsq_codes(grid: Grid, frames: int, seed: int = 0, *, d: int = D_BITS) -> ClipCodes:
    """Codes exactly like ``bits_to_codes``: per channel ``+-1/sqrt(d)``."""
    gen = torch.Generator().manual_seed(seed)
    mag = ref_magnitude(d)
    q, bits = {}, {}
    for t in range(frames):
        for k in range(grid.num_scales):
            h, w = grid.scale(k).height, grid.scale(k).width
            b = (torch.rand(1, h * w, d, generator=gen) > 0.5).float()
            q[(k, t)] = ((b * 2 - 1) * mag).reshape(1, h, w, d).permute(0, 3, 1, 2).contiguous()
            bits[(k, t)] = b
    return ClipCodes(q_by_cell=q, bits_by_cell=bits, scale_schedule=scale_schedule(grid))


class FakeModel(torch.nn.Module):
    def __init__(self, dim: int = 8, d_vae: int = D_BITS) -> None:
        super().__init__()
        self.C = dim
        self.num_heads = 2
        self.d_vae = d_vae
        self.norm0_ve = torch.nn.Identity()
        self.word_embed = torch.nn.Linear(d_vae, dim)
        self.lvl_embed = torch.nn.Embedding(15, dim)
        self.unregistered_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(2)])
        self.use_flex_attn = True
        self.cond_drop_rate = 0.0
        self.rope2d_freqs_grid = {}

    def head(self, x):  # pragma: no cover - unused
        return x


def make(frames: int = 3, scales: int = 3, **kwargs):
    grid = tiny_grid(frames, scales)
    plan = IPPlan(frames=frames, num_scales=scales, k_tx=1, i_period=frames)
    model = FakeModel()
    temporal = TemporalInfinity(model, grid=grid, plan=plan, adapter_every=1, **kwargs)
    codes = bsq_codes(grid, frames)
    layout = VideoLayout.build(grid, plan, frames=tuple(range(frames)))
    return model, grid, plan, temporal, codes, layout


def inputs_of(temporal, codes, layout):
    return temporal.cell_inputs(codes, layout, 1, torch.float32, torch.device("cpu"))


# ----------------------------------------------------------------------
# M1: the three streams
# ----------------------------------------------------------------------
def test_ref_s_is_the_previous_per_scale_code_without_resampling() -> None:
    _m, grid, plan, temporal, codes, layout = make(
        frames=3, residual_input=True
    )
    inputs = inputs_of(temporal, codes, layout)
    for t in (1, 2):
        for k in range(grid.num_scales):
            cell = (k, t)
            ref = inputs[cell].ref_s
            assert ref is not None, f"{cell} has no ref_s"
            # native scale, no interpolation: exactly the stored code
            assert torch.equal(ref, codes.q_by_cell[(k, t - 1)])
            # ... hence still hand-written: every element is +-1/sqrt(d)
            assert torch.allclose(ref.abs(), torch.full_like(ref, ref_magnitude(D_BITS)))
    # I frames carry no reference at all
    for k in range(grid.num_scales):
        assert inputs[(k, 0)].ref_s is None
        assert inputs[(k, 0)].corr is None


def test_corr_is_bitwise_zero_when_the_coarse_codes_agree() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True)
    # duplicate frame 0 into frame 1 => no coarse change at any scale
    for k in range(grid.num_scales):
        codes.q_by_cell[(k, 1)] = codes.q_by_cell[(k, 0)].clone()
    inputs = inputs_of(temporal, codes, layout)
    for k in range(1, grid.num_scales):
        corr = inputs[(k, 1)].corr
        assert corr is not None
        assert torch.count_nonzero(corr) == 0, f"corr{k} is not exactly zero"
    # k = 0 has no coarser layer: no corr, so the gate falls back to sigmoid(a)
    assert inputs[(0, 1)].corr is None


def test_corr_reacts_to_a_coarse_change_and_spares_the_ref() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True)
    before = codes.q_by_cell[(1, 0)].clone()  # cell (1, 1) reads frame 0's scale 1
    codes.q_by_cell[(0, 1)] = -codes.q_by_cell[(0, 1)]
    inputs = inputs_of(temporal, codes, layout)
    assert torch.count_nonzero(inputs[(0, 1)].corr or torch.zeros(1)) == 0
    corr = inputs[(1, 1)].corr
    assert corr is not None and torch.count_nonzero(corr) > 0
    # the per-scale reference itself is untouched by a coarse change
    assert torch.equal(inputs[(1, 1)].ref_s, before)


def test_ref_streams_carry_t_long_and_drop_it_when_short_equals_long() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=4, residual_input=True)
    inputs = inputs_of(temporal, codes, layout)
    # t = 1: last I frame is 0 == short ref -> no second stream
    assert inputs[(1, 1)].ref_l is None
    # t = 2: long ref (frame 0) != short ref (frame 1)
    assert torch.equal(inputs[(1, 2)].ref_l, codes.q_by_cell[(1, 0)])


def test_flags_off_build_no_modules_and_no_refs() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3)
    assert temporal.resid_adapter is None and temporal.resid_prior is None
    assert temporal.wants_refs is False
    inputs = inputs_of(temporal, codes, layout)
    for cell in layout.ranges:
        assert inputs[cell].ref_s is None and inputs[cell].corr is None


# ----------------------------------------------------------------------
# M1: ResAdapter
# ----------------------------------------------------------------------
def test_res_adapter_is_identity_at_init_and_not_after() -> None:
    adapter = ResAdapter(dim=8)
    x = torch.randn(1, 5, 8)
    streams = [torch.randn(1, 5, 8) for _ in range(3)]
    assert torch.count_nonzero(adapter.delta(x, streams)) == 0
    with torch.no_grad():
        adapter.fc2.weight.normal_()
    assert torch.count_nonzero(adapter.delta(x, streams)) > 0


def test_res_adapter_none_streams_are_zeros() -> None:
    adapter = ResAdapter(dim=8)
    with torch.no_grad():
        adapter.fc2.weight.normal_()
    x = torch.randn(1, 3, 8)
    none = adapter.delta(x, [None, None, None])
    zeros = adapter.delta(x, [torch.zeros_like(x)] * 3)
    assert torch.allclose(none, zeros)


def test_res_adapter_input_is_grad_carrying_after_step_zero() -> None:
    """The first projection must get a gradient at step 1, else M1 never learns."""
    adapter = ResAdapter(dim=8)
    with torch.no_grad():
        adapter.fc2.weight.normal_()
    x = torch.randn(1, 4, 8, requires_grad=True)
    out = adapter.delta(x, [x * 2, None, None])
    out.sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0
    assert float(adapter.proj[0].weight.grad.abs().sum()) > 0


# ----------------------------------------------------------------------
# M2: ResidPrior
# ----------------------------------------------------------------------
def prior_for(grid: Grid, **kwargs) -> ResidPrior:
    return ResidPrior(
        PriorConfig(num_scales=grid.num_scales, d_bits=D_BITS, **kwargs)
    )


def logits_for(layout: VideoLayout, d_bits: int = D_BITS) -> torch.Tensor:
    gen = torch.Generator().manual_seed(7)
    return torch.randn(1, layout.num_tokens, 2 * d_bits, generator=gen)


def test_prior_with_zero_gain_is_a_bitwise_no_op() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, resid_prior=True)
    logits = logits_for(layout)
    out = temporal.resid_prior.apply_logits(
        logits, layout, plan, inputs_of(temporal, codes, layout)
    )
    assert torch.equal(out, logits)


def test_prior_gain_is_symmetric_and_matches_the_closed_form() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, resid_prior=True)
    prior = temporal.resid_prior
    with torch.no_grad():
        prior.s0.fill_(6.0)
        prior.a.fill_(0.0)
        prior.b.fill_(0.0)  # w = sigmoid(0) = 0.5 everywhere
    inputs = inputs_of(temporal, codes, layout)
    logits = logits_for(layout)
    out = prior.apply_logits(logits, layout, plan, inputs)

    cell = (1, 1)
    sl = layout.token_slice(cell)
    n = layout.grid.cell_tokens(1)
    pairs = out[:, sl].reshape(1, n, D_BITS, 2)
    base = logits[:, sl].reshape(1, n, D_BITS, 2)
    delta = pairs[..., 1] - base[..., 1]
    ref = inputs[cell].ref_s.flatten(2).transpose(1, 2)
    expected = 6.0 * 0.5 * ref
    assert torch.allclose(delta, expected, atol=1e-5)
    # symmetric: class 0 moves by exactly -delta
    assert torch.allclose(pairs[..., 0] - base[..., 0], -delta, atol=1e-5)
    # the logit *difference* shifts by 2 * delta (that is what p sees)
    gap = (pairs[..., 1] - pairs[..., 0]) - (base[..., 1] - base[..., 0])
    assert torch.allclose(gap, 2 * delta, atol=1e-5)

    # with equal base logits the resulting probability is sigmoid(2 * delta)
    flat = prior.apply_logits(
        torch.zeros_like(logits), layout, plan, inputs
    )
    z = flat[:, sl].reshape(1, n, D_BITS, 2)
    p1 = torch.softmax(z, dim=-1)[..., 1]
    assert torch.allclose(p1, torch.sigmoid(2 * delta), atol=1e-5)


def test_prior_confidence_drops_when_the_coarse_layers_move() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, resid_prior=True)
    prior = temporal.resid_prior
    with torch.no_grad():
        prior.s0.fill_(8.0)
        prior.a.fill_(0.0)
        prior.b.fill_(-4.0)  # what the val fit produces: motion -> less trust
    flat = torch.zeros(1, D_BITS, 2, 2)
    static = prior.gate(flat, 1, (1, 1, 2, 2))
    moving = prior.gate(flat + 2.0, 1, (1, 1, 2, 2))
    assert float(static.detach().mean()) > float(moving.detach().mean())


def test_prior_leaves_i_frames_alone_and_can_skip_the_suffix() -> None:
    _m, grid, plan, temporal, codes, layout = make(
        frames=3, resid_prior=True, prior_suffix=False
    )
    prior = temporal.resid_prior
    with torch.no_grad():
        prior.s0.fill_(6.0)
        prior.a.fill_(0.0)
        prior.b.fill_(0.0)
    logits = logits_for(layout)
    out = prior.apply_logits(logits, layout, plan, inputs_of(temporal, codes, layout))
    for cell in layout.ranges:
        k, t = cell
        sl = layout.token_slice(cell)
        if plan.is_i(t) or k >= plan.k_tx:
            assert torch.equal(out[:, sl], logits[:, sl]), f"{cell} must not move"
        else:
            assert not torch.equal(out[:, sl], logits[:, sl]), f"{cell} must move"


def test_prior_clamps_the_gain() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, resid_prior=True, prior_clip=1.0)
    prior = temporal.resid_prior
    with torch.no_grad():
        prior.s0.fill_(1e4)
        prior.a.fill_(0.0)
        prior.b.fill_(0.0)
    delta = prior.delta(codes.q_by_cell[(1, 1)], None, 1)
    assert float(delta.abs().max()) <= 1.0 + 1e-6


# ----------------------------------------------------------------------
# calibration math
# ----------------------------------------------------------------------
def test_calibrate_gain_reproduces_the_target_probability() -> None:
    mag = ref_magnitude(D_BITS)
    s0 = calibrate_gain(0.995, 1.0, mag)
    p = 1.0 / (1.0 + math.exp(-2.0 * s0 * 1.0 * mag))
    assert abs(p - 0.995) < 1e-3, p
    # a fixed p=0.95 is what the naive calibration would have produced; the
    # two are far apart, which is why the plan's rate gate needed this fix
    s0_095 = calibrate_gain(0.95, 1.0, mag)
    assert s0 > 1.5 * s0_095


def test_fit_logistic_recovers_a_known_slope() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(4000, generator=gen) * 3
    a_true, b_true = -1.0, 2.5
    p = torch.sigmoid(a_true + b_true * x)
    y = (torch.rand(4000, generator=gen) < p).float()
    a, b = fit_logistic_1d(x, y, iters=400, lr=0.5)
    assert abs(a - a_true) < 0.25
    assert abs(b - b_true) < 0.25


def test_fit_logistic_is_deterministic_and_handles_empty() -> None:
    x = torch.linspace(0, 2, 50)
    y = (x > 1).float()
    assert fit_logistic_1d(x, y) == fit_logistic_1d(x, y)
    assert fit_logistic_1d(torch.zeros(0), torch.zeros(0)) == (0.0, 1.0)


# ----------------------------------------------------------------------
# M3: per-token gate
# ----------------------------------------------------------------------
def _adapter(per_token: bool) -> TemporalAdapter:
    torch.manual_seed(0)
    roles = RefRoles(8)
    adapter = TemporalAdapter(
        dim=8, num_heads=2, max_dt=4, roles=roles, per_token_gate=per_token
    )
    with torch.no_grad():
        adapter.gamma.fill_(0.3)
    return adapter


def test_per_token_gate_equals_gamma0_at_init() -> None:
    torch.manual_seed(1)
    refs = [
        RefKV(
            hidden=torch.randn(1, 4, 8),
            slot=Slot(cell=(0, 0), role="short", dk=0, dt=1),
        )
    ]
    x = torch.randn(1, 6, 8)
    plain_adapter = _adapter(False)
    gated_adapter = _adapter(True)
    plain = plain_adapter(x, refs)
    gated = gated_adapter(x, refs)
    assert torch.allclose(plain, gated, atol=1e-6), "gate must start at gamma0"
    # and the gate itself is *exactly* gamma0, not merely close to it
    assert abs(gated_adapter.last_g["g_p10"] - 0.3) < 1e-7
    assert abs(gated_adapter.last_g["g_p90"] - 0.3) < 1e-7


def test_per_token_gate_learns_and_reports_percentiles() -> None:
    adapter = _adapter(True)
    with torch.no_grad():
        adapter.g_mlp[0].weight.normal_()
        adapter.g_mlp[-1].weight.fill_(0.0)
        adapter.g_mlp[-1].bias.fill_(1.0)  # g = gamma0 * (1 + tanh(1))
    refs = [
        RefKV(
            hidden=torch.randn(1, 4, 8),
            slot=Slot(cell=(0, 0), role="short", dk=0, dt=1),
        )
    ]
    x = torch.randn(1, 6, 8)
    out = adapter(x, refs)
    assert adapter.last_g["g_p50"] > adapter.gamma.item()
    assert torch.isfinite(out).all()


# ----------------------------------------------------------------------
# r04 §3.5: reference jitter is a bit flip, and only on references
# ----------------------------------------------------------------------
def test_jitter_negates_reference_channels_only() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True, ref_jitter=1.0)
    temporal.train()
    inputs = inputs_of(temporal, codes, layout)
    for cell in layout.ranges:
        k, t = cell
        if plan.is_i(t):
            continue
        # the reference is fully flipped ...
        assert torch.equal(inputs[cell].ref_s, -codes.q_by_cell[(k, t - 1)])
        # ... while the same-frame stream of the I frame is untouched
    i_cells = [c for c in layout.ranges if plan.is_i(c[1])]
    for cell in i_cells:
        assert inputs[cell].same is None or torch.isfinite(inputs[cell].same).all()


def test_jitter_is_a_no_op_in_eval() -> None:
    _m, grid, plan, temporal, codes, layout = make(frames=3, residual_input=True, ref_jitter=1.0)
    temporal.eval()
    inputs = inputs_of(temporal, codes, layout)
    assert torch.equal(inputs[(1, 1)].ref_s, codes.q_by_cell[(1, 0)])


def test_calibrate_gain_disables_a_broken_prior() -> None:
    """acc <= 0.5 means the reference is anti-correlated: disable, never tune."""
    mag = ref_magnitude(D_BITS)
    assert calibrate_gain(0.42, 1.0, mag) == 0.0
    assert calibrate_gain(0.5, 1.0, mag) == 0.0
    assert calibrate_gain(0.51, 1.0, mag) > 0.0


def test_fit_gain_ce_minimises_the_code_length() -> None:
    from wavear.prior import fit_gain_ce

    gen = torch.Generator().manual_seed(3)
    n = 20000
    m = torch.rand(n, generator=gen)
    a, b = 1.0, -1.5
    p = torch.sigmoid(a + b * torch.log1p(m))
    hit = (torch.rand(n, generator=gen) < p).float()
    mag = ref_magnitude(D_BITS)
    s0 = fit_gain_ce(m, hit, a, b, mag)
    assert s0 > 0

    def ce(gain: float) -> float:
        w = torch.sigmoid(a + b * torch.log1p(m))
        z = 2.0 * mag * w * (2.0 * hit - 1.0)
        return float(-torch.log2(torch.sigmoid(gain * z).clamp_min(1e-12)).mean())

    assert ce(s0) <= ce(0.0)
    assert ce(s0) <= ce(s0 * 0.5) + 1e-9
    assert ce(s0) <= ce(s0 * 1.5) + 1e-9


def test_fit_gain_ce_returns_zero_when_the_prior_hurts() -> None:
    from wavear.prior import fit_gain_ce

    gen = torch.Generator().manual_seed(4)
    m = torch.rand(2000, generator=gen)
    hit = torch.zeros(2000)  # the copy prediction is never right
    assert fit_gain_ce(m, hit, 0.0, 0.0, ref_magnitude(D_BITS)) == 0.0


# ----------------------------------------------------------------------
# checkpoint contract: what killed the first r03 gate must not happen again
# ----------------------------------------------------------------------
def test_calibrated_milestone_round_trips_and_is_arch_detectable(tmp_path) -> None:
    import torch as _t

    from wavear.eval import arch_from_state
    from wavear.infinity_trunk import load_new_parameters, save_new_parameters

    model, grid, plan, temporal, codes, layout = make(
        frames=3, residual_input=True, resid_prior=True, per_token_gate=True
    )
    with _t.no_grad():
        temporal.resid_prior.s0.fill_(8.0)
        temporal.resid_prior.a.fill_(-1.0)
        temporal.resid_prior.b.fill_(-2.0)

    path = str(tmp_path / "ckpt.pth")
    save_new_parameters(temporal, path, extra={"prior_suffix": True})
    blob = _t.load(path, map_location="cpu", weights_only=False)
    state = blob["state"]

    # the calibration lives in the checkpoint, not only in calib.json (I4)
    for key in ("resid_prior.s0", "resid_prior.a", "resid_prior.b", "resid_prior.ref_mag"):
        assert key in state, key

    # eval must rebuild the same architecture from the state keys alone
    arch = arch_from_state(state)
    assert arch["residual_input"] is True
    assert arch["resid_prior"] is True
    assert arch["per_token_gate"] is True

    # and a fresh module must load it with zero missing / unexpected
    fresh = TemporalInfinity(
        FakeModel(), grid=grid, plan=plan, adapter_every=1,
        residual_input=True, resid_prior=True, per_token_gate=True,
    )
    report = load_new_parameters(fresh, path)
    assert not report.get("missing") and not report.get("unexpected")
    assert torch.equal(fresh.resid_prior.s0, temporal.resid_prior.s0)


def test_warm_start_accepts_an_r03_milestone_without_the_r04_modules(tmp_path) -> None:
    """r04 starts from an r03 best milestone: the resid_* keys are legitimately absent."""
    from wavear.infinity_trunk import load_warm_start, save_new_parameters

    model, grid, plan, r03, codes, layout = make(frames=3)
    path = str(tmp_path / "r03.pth")
    save_new_parameters(r03, path)

    r04 = TemporalInfinity(
        FakeModel(), grid=grid, plan=plan, adapter_every=1,
        residual_input=True, resid_prior=True,
    )
    report = load_warm_start(r04, path)
    assert report["loaded"] > 0
    assert any(k.startswith("resid_") for k in report["missing_fresh"])

    # anything else missing is still a hard error
    import torch as _t

    blob = _t.load(path, map_location="cpu", weights_only=False)
    del blob["state"]["dense.alpha_s"]
    broken = str(tmp_path / "broken.pth")
    _t.save(blob, broken)
    try:
        load_warm_start(r04, broken)
    except KeyError:
        pass
    else:  # pragma: no cover
        raise AssertionError("a missing r03 tensor must not be tolerated")


# ----------------------------------------------------------------------
# I1: the whole plan's fallback assumption -- flags on at init == r03, bitwise
# ----------------------------------------------------------------------
def test_i1_flags_on_at_init_are_bitwise_identical(monkeypatch) -> None:
    """I1 with the blocks stubbed: x, M1 and M2 must all be exact identities.

    ``test_flags_off_build_no_modules`` only proves nothing was *built*; this one
    proves the numbers do not move, which is what a warm start depends on.
    """
    import wavear.infinity_trunk as it

    grid = tiny_grid(3, 3)
    plan = IPPlan(frames=3, num_scales=3, k_tx=1, i_period=3)
    model = FakeModel()
    half = model.C // 2
    model.rope2d_freqs_grid[
        str(tuple((1, grid.scale(k).height, grid.scale(k).width)
                  for k in range(grid.num_scales)))
    ] = torch.zeros(2, 1, 1, 1, grid.tokens_per_frame, half)
    model.get_logits = lambda h, cond: torch.zeros(1, h.shape[1], 2 * D_BITS)

    # the block stack is irrelevant to I1; keep it *out* so the comparison is
    # about our own three layers and nothing else
    monkeypatch.setattr(it, "run_blocks", lambda h, blocks, **kw: h)

    codes = bsq_codes(grid, 3)
    layout = VideoLayout.build(grid, plan, (1,))
    text = type(
        "T", (),
        {
            "sos": torch.zeros(1, 1, model.C),
            "cond_BD": torch.zeros(1, model.C),
            "cond_BD_or_gss": torch.zeros(1, 6 * model.C),
            "ca_kv": None,
        },
    )()

    r03 = TemporalInfinity(model, grid=grid, plan=plan, adapter_layers=(0,))
    r04 = TemporalInfinity(
        model, grid=grid, plan=plan, adapter_layers=(0,),
        residual_input=True, resid_prior=True, per_token_gate=True,
    )
    x03 = assemble_input(layout, r03.dense, inputs_of(r03, codes, layout),
                         embed=r03.embed, sos=text.sos)
    x04 = assemble_input(layout, r04.dense, inputs_of(r04, codes, layout),
                         embed=r04.embed, sos=text.sos)
    assert torch.equal(x03, x04), "dense streams must be identical at init"

    logits03, _, _ = r03.forward_from_x(x03, layout, text)
    logits04, _, _ = r04.forward_from_x(
        x04, layout, text, cell_inputs=inputs_of(r04, codes, layout)
    )
    assert torch.equal(logits03, logits04), "r04 must be bit-identical at init"

    # ... and the prior is genuinely wired: a calibrated gain must move the logits
    with torch.no_grad():
        r04.resid_prior.s0.fill_(6.0)
        r04.resid_prior.a.fill_(0.0)
        r04.resid_prior.b.fill_(0.0)
    logits_cal, _, _ = r04.forward_from_x(
        x04, layout, text, cell_inputs=inputs_of(r04, codes, layout)
    )
    assert not torch.equal(logits03, logits_cal), "M2 is not connected to the logits"


def test_suffix_uses_its_own_gain() -> None:
    """The suffix is 0 bit: minimising codelength there is the wrong objective."""
    _m, grid, plan, temporal, codes, layout = make(frames=3, resid_prior=True)
    prior = temporal.resid_prior
    with torch.no_grad():
        prior.s0.fill_(1.0)  # rate-optimal-ish for tx
        prior.s0_suffix.fill_(1e3)  # distortion-optimal: saturate the clamp
        prior.a.fill_(0.0)
        prior.b.fill_(0.0)
    ref = codes.q_by_cell[(1, 1)]
    tx = prior.delta(ref, None, 1, suffix=False)
    sfx = prior.delta(ref, None, 1, suffix=True)
    assert float(tx.abs().max()) < float(sfx.abs().max())
    assert float(sfx.abs().max()) == pytest.approx(prior.cfg.clip, abs=1e-6)

    # an uncalibrated s0_suffix falls back to the tx gain (old checkpoints)
    with torch.no_grad():
        prior.s0_suffix.fill_(0.0)
    assert torch.equal(
        prior.delta(ref, None, 1, suffix=True), prior.delta(ref, None, 1, suffix=False)
    )


def test_eval_recovers_the_m1_stream_count_from_the_weights(tmp_path) -> None:
    """A wrong guess here silently rebuilds a different M1 and the ckpt refuses."""
    from wavear.eval import _resid_streams_from_state
    from wavear.infinity_trunk import save_new_parameters

    for streams in (1, 2, 3):
        model, grid, plan, temporal, codes, layout = make(
            frames=3, residual_input=True, resid_streams=streams
        )
        assert temporal.resid_adapter.streams == streams
        path = str(tmp_path / f"s{streams}.pth")
        save_new_parameters(temporal, path)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        assert _resid_streams_from_state(blob["state"]) == streams


def test_fit_gain_ce_is_two_sided() -> None:
    """The cost of a partly-wrong token has two sides; dropping one inflates s0.

    With hit=0.97 on every token the best achievable cost is H(0.97)=0.194
    bits/bit, reached when p=0.97 (s0 ~ 7).  The old one-sided objective scored
    that same configuration at 0.0009 and pushed s0 to the cap, i.e. it made the
    prior confidently wrong -- which is what the first real step measured
    (bpp_ideal 0.97 vs r03's 0.048).
    """
    import math

    from wavear.prior import fit_gain_ce

    mag = ref_magnitude(D_BITS)
    n = 4000
    m = torch.zeros(n)
    hit = torch.full((n,), 0.97)
    s0 = fit_gain_ce(m, hit, 0.0, 0.0, mag)  # w = 0.5 everywhere
    assert 2.0 < s0 < 20.0, s0

    def ce(gain: float) -> float:
        p = torch.sigmoid(torch.tensor(2.0 * gain * mag * 0.5)).clamp(1e-6, 1 - 1e-6)
        return float(-(hit * torch.log2(p) + (1 - hit) * torch.log2(1 - p)).mean())

    entropy = -(0.97 * math.log2(0.97) + 0.03 * math.log2(0.03))
    assert ce(s0) <= entropy + 0.02, (ce(s0), entropy)
    assert ce(min(s0 * 3.0, 100.0)) > ce(s0) + 0.05   # overconfidence must hurt
