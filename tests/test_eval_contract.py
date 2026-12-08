"""Contract test for ``wavear.eval`` (written by Diffusion, implementation by AR).

Runs the **whole** encode -> stream -> decode path on a *random* small trunk
(``pn=0.06M``, 125M, Gate 0 per AGENTS §7.1): the 2B is never used to validate
code.  Gated on GPU because it needs the real frozen VAE + the Infinity trunk.

    WAVEAR_GPU_TESTS=1 python -m pytest tests/test_eval_contract.py -q

What it pins (AGENTS §7.5, `docs/groups/diffusion/EVAL_REQUEST.md §3`):

1. header / container ``to_bytes -> from_bytes`` round-trip;
2. ``decode_stream`` has no GT in its signature (structural ``gt_leak = 0``);
3. decoding twice from the same bytes is bit-identical, and dropping the
   encoder's ``codes`` first changes nothing;
4. transmitted cells decode to exactly the transmitted bits;
5. suffix cells are **generated** (differ from the GT bits and from the GT ``q``);
6. rate accounting: ``nominal_bits`` = tx tokens x d_bits + header; payload read
   == tx bits; I-frame tokens counted;
7. the pass count is the documented ``1 + max(0, K-1-k_tx)`` per P frame
   (regression guard for the 2026-12-08 perf fix);
8. a stream decoded with the wrong ``k_tx`` / ``i_period`` is refused;
9. payload/header disagreement (trailing bits) is refused.
"""

from __future__ import annotations

import inspect
import os

import pytest

torch = pytest.importorskip("torch")

VAE_DEFAULT = (
    "/gdata1/zhaojy/models/hf/hub/models--FoundationVision--Infinity/snapshots/"
    "e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth"
)

PN = "0.06M"
FRAMES = 2
K_TX = 4  # k_tx >= 1; suffix = scales K_TX..K-1

pytestmark = pytest.mark.skipif(
    os.environ.get("WAVEAR_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU contract test: set WAVEAR_GPU_TESTS=1 on a GPU node (G121 / 4090D)",
)


@pytest.fixture(scope="module")
def run():
    """One random-trunk clip: codes, stream bytes and a decode result."""
    from wavear.eval import decode_stream, encode_stream, header_for
    from wavear.grid import Grid, Scale
    from wavear.infinity_trunk import (
        TemporalInfinity,
        build_random_infinity,
        load_vae,
        null_label,
        prepare_text,
    )
    from wavear.ip import IPPlan
    from wavear.mrtc import gop_plan
    from wavear.resolution import H_DIV_W_169, register_169, scales_for
    from wavear.token import scale_schedule
    from wavear.tok_vae import encode_clip

    vae_path = os.environ.get("WAVEAR_VAE", VAE_DEFAULT)
    if not os.path.exists(vae_path):
        pytest.skip(f"VAE not found: {vae_path}")

    register_169()
    # scales_for is the (t,h,w) ladder; the tokenizer is per-frame, so the
    # schedule is the same ladder with t=1 (wavear.token.scale_schedule).
    ladder = scales_for(PN, H_DIV_W_169)
    grid = Grid(
        scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(ladder)),
        frames=FRAMES,
    )
    schedule = scale_schedule(grid)
    height, width = schedule[-1][1] * 16, schedule[-1][2] * 16

    vae = load_vae(vae_path, 32)
    model = build_random_infinity(
        vae, model_type="infinity_layer12_po2", pn=PN, batch_size=1
    )
    plan = IPPlan(
        frames=FRAMES, num_scales=grid.num_scales, k_tx=K_TX, i_period=FRAMES
    )
    temporal = TemporalInfinity(model, grid=grid, plan=plan).to("cuda")
    text = prepare_text(model, null_label(model, 1))

    torch.manual_seed(0)
    frames = torch.rand(1, 3, FRAMES, height, width, device="cuda") * 2 - 1
    with torch.no_grad():
        codes, _ = encode_clip(vae, frames, schedule, temporal=False)

    stream_plan = gop_plan(grid, K_TX, i_period=FRAMES)
    header = header_for(grid, stream_plan, height, width, i_period=FRAMES)
    stream = encode_stream(codes, stream_plan, header)
    raw = stream.to_bytes()

    result = decode_stream(
        raw, model=model, vae=vae, text=text, grid=grid, temporal=temporal
    )
    return {
        "vae": vae,
        "model": model,
        "text": text,
        "grid": grid,
        "temporal": temporal,
        "plan": stream_plan,
        "header": header,
        "codes": codes,
        "raw": raw,
        "result": result,
        "schedule": schedule,
        "height": height,
        "width": width,
    }


def test_header_round_trip(run):
    from wavear.protocol import Bitstream, Header

    header = run["header"]
    restored, used = Header.from_bytes(header.to_bytes())
    assert used == len(header.to_bytes())
    assert restored == header
    parsed = Bitstream.from_bytes(run["raw"])
    assert parsed.header == header
    assert parsed.side == {}


def test_signature_has_no_ground_truth():
    from wavear.eval import decode_stream

    params = set(inspect.signature(decode_stream).parameters)
    forbidden = {"codes", "gt", "frames", "image", "bits", "recon"}
    assert not (params & forbidden), f"decode_stream takes GT-ish args: {params & forbidden}"


def test_decode_is_reproducible(run):
    """Same bytes twice -> identical pixels (determinism, no hidden state).

    "The decoder does not see the encoder's tensors" is enforced structurally by
    ``test_signature_has_no_ground_truth`` and empirically by
    ``test_suffix_is_generated_not_copied``: a leak would make the suffix equal
    the GT codes.
    """
    from wavear.eval import decode_stream

    first = run["result"].recon
    again = decode_stream(
        run["raw"],
        model=run["model"],
        vae=run["vae"],
        text=run["text"],
        grid=run["grid"],
        temporal=run["temporal"],
    )
    assert torch.equal(first, again.recon), "decoding the same bytes twice must be identical"


def _reference_bits(run):
    """Naive reference decode through the *training* input path.

    One forward per cell, using ``temporal.forward_window`` -> ``cell_inputs``
    (which implements ``state = same-frame coarser``) and a fresh cache copy per
    pass so only the final (fully known) pass is captured.  The fast path in
    ``wavear.eval`` must reproduce this bit for bit.
    """
    from wavear.protocol import Bitstream, RawBitCoder
    from wavear.token import ClipCodes, bits_to_codes

    grid, vae, temporal = run["grid"], run["vae"], run["temporal"]
    plan, text, schedule = run["plan"], run["text"], run["schedule"]
    n_bits = run["header"].d_bits
    total_cells = grid.num_scales
    flat = RawBitCoder().decode(Bitstream.from_bytes(run["raw"]).payload).cuda()
    cursor = 0
    cache: dict = {}
    out: dict = {}
    for t in range(grid.frames):
        limit = total_cells if plan.is_i(t) else plan.k_tx
        q = {
            (k, t): torch.zeros_like(run["codes"].q_by_cell[(k, t)])
            for k in range(total_cells)
        }
        for k in range(limit):
            h, w = grid.scale(k).height, grid.scale(k).width
            chunk = flat[cursor : cursor + h * w * n_bits]
            cursor += h * w * n_bits
            bits = chunk.reshape(1, h * w, n_bits).float()
            out[(k, t)] = bits
            q[(k, t)] = bits_to_codes(vae.quantizer, bits, h, w)

        def forward(known_q):
            codes = ClipCodes(
                q_by_cell=dict(known_q),
                bits_by_cell={
                    c: torch.zeros(1, grid.cell_tokens(c[0]), n_bits) for c in known_q
                },
                scale_schedule=schedule,
            )
            snapshot = {layer: dict(bucket) for layer, bucket in cache.items()}
            logits, _, layout = temporal.forward_window(
                codes, text, frames=(t,), cache=snapshot
            )
            return logits, layout, snapshot

        if limit == total_cells:  # I frame: one pass builds the cache
            _, _, cache = forward(q)
            continue
        for k in range(limit, total_cells):
            logits, layout, snapshot = forward(q)
            h, w = grid.scale(k).height, grid.scale(k).width
            sl = layout.token_slice((k, t))
            cell_logits = logits[:, sl].reshape(1, h * w, n_bits, 2)
            bits = cell_logits.argmax(dim=-1).squeeze(-1).float()
            out[(k, t)] = bits
            q[(k, t)] = bits_to_codes(vae.quantizer, bits, h, w)
            cache = snapshot  # keep the capture of the newest (most complete) pass
    return out


def test_matches_the_training_path_reference(run):
    """Fast per-scale decode == one-forward-per-cell through ``cell_inputs``."""
    reference = _reference_bits(run)
    result = run["result"]
    assert set(reference) == set(result.bits_by_cell)
    for cell, want in reference.items():
        got = result.bits_by_cell[cell]
        diff = int((got.bool() != want.bool()).sum())
        assert diff == 0, f"cell {cell}: {diff} bits differ from the reference decode"


def test_transmitted_cells_are_exact(run):
    from wavear.protocol import Bitstream, RawBitCoder

    result = run["result"]
    codes = run["codes"]
    bits = RawBitCoder().decode(Bitstream.from_bytes(run["raw"]).payload)
    # the container pads to whole bytes; only the padding may be unread
    assert 0 <= bits.numel() - result.stats["payload_bits_read"] < 8
    # every transmitted cell was read from the payload, so the decode equals it
    tx = run["plan"].tx_cells()
    assert len(tx) > 0
    for cell in tx:
        got = result.bits_by_cell[cell].reshape(-1).bool()
        want = codes.bits_by_cell[cell].reshape(-1).bool()
        assert torch.equal(got, want), f"transmitted cell {cell} was not read from the stream"


def test_suffix_is_generated_not_copied(run):
    result = run["result"]
    codes = run["codes"]
    suffix = run["plan"].suffix_cells(1)
    assert suffix, "a P frame must have suffix cells"
    bit_diff = max(
        float((result.bits_by_cell[c] != codes.bits_by_cell[c]).float().mean())
        for c in suffix
    )
    assert bit_diff > 0.01, "suffix bits equal the GT bits: the decoder leaked GT"
    q_diff = max(
        float((result.q_by_cell[c] - codes.q_by_cell[c]).abs().max()) for c in suffix
    )
    assert q_diff > 1e-6, "suffix q equals the GT q: the decoder leaked GT"
    assert set(result.uncertainty) == set(suffix), "uncertainty must cover the suffix"


def test_rate_accounting(run):
    header = run["header"]
    result = run["result"]
    plan = run["plan"]
    stats = result.stats
    tx_tokens = sum(run["grid"].cell_tokens(c[0]) for c in plan.tx_cells())
    i_tokens = sum(
        run["grid"].cell_tokens(c[0]) for c in plan.tx_cells() if plan.is_i(c[1])
    )
    overhead = 8 * (stats["header_bytes"] + stats["side_bytes"])
    assert stats["tx_tokens"] == tx_tokens
    assert stats["i_tokens"] == i_tokens > 0
    assert stats["nominal_bits"] == tx_tokens * header.d_bits + overhead
    assert stats["payload_bits_read"] == tx_tokens * header.d_bits
    assert stats["bitstream_bytes"] == len(run["raw"])
    assert stats["bitstream_bytes"] - (tx_tokens * header.d_bits // 8) < 64
    pixels = header.height * header.width * header.frames
    assert stats["nominal_bpp"] == pytest.approx(stats["nominal_bits"] / pixels)


def test_pass_count_matches_the_documented_budget(run, monkeypatch):
    """Regression guard for the 2026-12-08 perf fix (13 -> 1+K-1-k_tx per frame)."""
    import wavear.eval as ev

    calls = {"n": 0}
    original = ev._forward_frame

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(ev, "_forward_frame", counting)
    ev.decode_stream(
        run["raw"],
        model=run["model"],
        vae=run["vae"],
        text=run["text"],
        grid=run["grid"],
        temporal=run["temporal"],
    )
    per_p = 1 + max(0, run["grid"].num_scales - 1 - K_TX)
    expected = 1 + (FRAMES - 1) * per_p  # frame 0 is the I anchor: one pass
    assert calls["n"] == expected, f"{calls['n']} forwards, expected {expected}"


def test_wrong_k_tx_or_gop_is_refused(run):
    from wavear.eval import decode_stream
    from wavear.ip import IPPlan

    temporal = run["temporal"]
    good = temporal.plan
    try:
        temporal.plan = IPPlan(
            frames=good.frames,
            num_scales=good.num_scales,
            k_tx=good.k_tx + 1,
            i_period=good.resolved_i_period,
        )
        with pytest.raises(ValueError, match="k_tx"):
            decode_stream(
                run["raw"],
                model=run["model"],
                vae=run["vae"],
                text=run["text"],
                grid=run["grid"],
                temporal=temporal,
            )
        temporal.plan = IPPlan(
            frames=good.frames,
            num_scales=good.num_scales,
            k_tx=good.k_tx,
            i_period=good.resolved_i_period + 1,
        )
        with pytest.raises(ValueError, match="i_period"):
            decode_stream(
                run["raw"],
                model=run["model"],
                vae=run["vae"],
                text=run["text"],
                grid=run["grid"],
                temporal=temporal,
            )
    finally:
        temporal.plan = good


def test_payload_length_is_checked(run):
    from wavear.eval import decode_stream
    from wavear.protocol import Bitstream

    stream = Bitstream.from_bytes(run["raw"])
    bad = Bitstream(
        header=stream.header, payload=stream.payload + b"\x00", side=stream.side
    )
    with pytest.raises(ValueError, match="trailing"):
        decode_stream(
            bad.to_bytes(),
            model=run["model"],
            vae=run["vae"],
            text=run["text"],
            grid=run["grid"],
            temporal=run["temporal"],
        )
