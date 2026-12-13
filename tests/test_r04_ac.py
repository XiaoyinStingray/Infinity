"""Entropy coder plumbing (r04 M4).

The coder itself is ``torchac`` (prebuilt; owner decision: do not write an
arithmetic coder from scratch), so what is tested here is everything *we* own:

* the probability quantisation that makes an encoder pass and a per-scale
  decoder pass agree,
* the per-cell framing (an arithmetic stream is not self-delimiting),
* the header flags (a raw stream must stay byte-identical), and
* the cell-by-cell loop, with ``RawBitCoder`` standing in for the real coder so
  the plumbing runs on a machine without ``torchac``.

``torchac`` itself is exercised only when it is importable (the cluster image).
"""

from __future__ import annotations

import pytest
import torch

from wavear.protocol import (
    FLAG_AC_PYTHON,
    FLAG_ENTROPY_AC,
    PROB_BITS,
    Bitstream,
    Header,
    RawBitCoder,
    pack_cell_chunks,
    quantize_prob,
    unpack_cell_chunks,
)


def probs_from_p1(p1: torch.Tensor) -> torch.Tensor:
    return torch.stack([1.0 - p1, p1], dim=-1)


def random_case(n: int, seed: int, *, lo: float = 0.02, hi: float = 0.99):
    gen = torch.Generator().manual_seed(seed)
    p1 = torch.rand(n, generator=gen) * (hi - lo) + lo
    bits = (torch.rand(n, generator=gen) < p1).float()
    return bits, probs_from_p1(p1)


# ----------------------------------------------------------------------
# quantisation: the encoder/decoder agreement contract
# ----------------------------------------------------------------------
def test_quantisation_is_bounded_away_from_zero_and_one() -> None:
    p1 = torch.tensor([0.0, 1e-9, 1e-4, 0.5, 0.9999, 1.0])
    q = quantize_prob(p1)
    step = 1 << (16 - PROB_BITS)
    assert int(q.min()) >= step
    assert int(q.max()) <= 65536 - step
    assert int(q[3]) == 32768


def test_quantisation_is_monotone_and_idempotent_on_grid_points() -> None:
    p1 = torch.tensor([1e-4, 0.05, 0.25, 0.5, 0.75, 0.9999])
    q = quantize_prob(p1)
    assert torch.all(q[1:] > q[:-1]), q
    # a value already on the grid quantises to itself
    grid = torch.tensor([1 / 4096, 0.25, 0.75, 4095 / 4096])
    once = quantize_prob(grid)
    again = quantize_prob(once.float() / 65536.0)
    assert torch.equal(again, once)


def test_a_tiny_float_shift_usually_does_not_move_the_grid() -> None:
    """Why 12 bits is enough: a bf16-scale shift rarely crosses a bin."""
    bits, probs = random_case(4000, seed=11)
    shifted = (probs * (1 + 1e-3)).clamp(1e-9, 1 - 1e-9)
    shifted = shifted / shifted.sum(-1, keepdim=True)
    moved = (quantize_prob(shifted[..., 1]) != quantize_prob(probs[..., 1])).float().mean()
    assert float(moved) < 0.01


# ----------------------------------------------------------------------
# per-cell framing
# ----------------------------------------------------------------------
def test_cell_framing_round_trip() -> None:
    chunks = [b"", b"a", b"2345678901234567890"]
    assert unpack_cell_chunks(pack_cell_chunks(chunks), len(chunks)) == chunks


def test_cell_framing_rejects_a_count_mismatch_trailing_bytes_and_oversize() -> None:
    packed = pack_cell_chunks([b"ab", b"cd"])
    with pytest.raises(ValueError):
        unpack_cell_chunks(packed, 3)
    with pytest.raises(ValueError):
        unpack_cell_chunks(packed + b"\x00", 2)
    with pytest.raises(ValueError):
        pack_cell_chunks([b"\x00" * 0x10000])


# ----------------------------------------------------------------------
# the cell-by-cell loop (coder-agnostic: RawBitCoder stands in for torchac)
# ----------------------------------------------------------------------
def cells_round_trip(coder, cell_bits: list[torch.Tensor], cell_probs: list[torch.Tensor]):
    chunks = [coder.encode(bits, probs) for bits, probs in zip(cell_bits, cell_probs)]
    payload = pack_cell_chunks(chunks)
    frames = unpack_cell_chunks(payload, len(chunks))
    out = [coder.decode(chunk, probs) for chunk, probs in zip(frames, cell_probs)]
    return out, chunks, payload


def test_cell_loop_keeps_order_and_bits() -> None:
    """Order matters: the payload has no index table, only the plan's order."""
    sizes = [1, 4, 9, 16]
    cell_bits, cell_probs = [], []
    for index, n in enumerate(sizes):
        bits, probs = random_case(n * 32, seed=index)
        cell_bits.append(bits)
        cell_probs.append(probs)
    out, chunks, payload = cells_round_trip(RawBitCoder(), cell_bits, cell_probs)
    for got, want in zip(out, cell_bits):
        assert torch.equal(got.reshape(-1), want.reshape(-1))
    # two bytes of framing per cell, plus two for the count
    assert len(payload) == 2 + sum(len(c) + 2 for c in chunks)


def test_cell_loop_uses_the_plan_order_not_the_payload() -> None:
    """The payload carries no index table: cell i is the i-th transmitted cell."""
    coder = RawBitCoder()
    first = torch.ones(32)
    second = torch.zeros(128)
    probs_a = probs_from_p1(torch.full((32,), 0.9))
    probs_b = probs_from_p1(torch.full((128,), 0.9))
    payload = pack_cell_chunks([coder.encode(first, probs_a), coder.encode(second, probs_b)])
    chunks = unpack_cell_chunks(payload, 2)
    assert coder.decode(chunks[0], probs_a).numel() == 32
    assert coder.decode(chunks[1], probs_b).numel() == 128
    assert float(coder.decode(chunks[0], probs_a).float().sum()) == 32.0


# ----------------------------------------------------------------------
# header flags / backwards compatibility
# ----------------------------------------------------------------------
def _header(**kwargs) -> Header:
    base = dict(
        frames=4, scales=3, k_tx=2, i_period=4, height=64, width=64,
        i_flags=(True, False, False, False),
    )
    base.update(kwargs)
    return Header(**base)


def test_header_entropy_flags_round_trip() -> None:
    for ac, py in ((False, False), (True, False), (True, True)):
        header = _header(entropy_ac=ac, ac_python=py)
        back, used = Header.from_bytes(header.to_bytes())
        assert used == len(header.to_bytes())
        assert back.entropy_ac is ac and back.ac_python is py


def test_a_raw_stream_is_unchanged_by_the_new_flags() -> None:
    """The flags live in an existing byte: header size must not move."""
    header = _header()
    assert header.to_bytes()[4] & FLAG_ENTROPY_AC == 0
    assert header.to_bytes()[4] & FLAG_AC_PYTHON == 0
    blob = Bitstream(header=header, payload=b"\x00" * 8).to_bytes()
    back = Bitstream.from_bytes(blob)
    assert back.header.entropy_ac is False and len(back.payload) == 8


# ----------------------------------------------------------------------
# torchac (only on the image)
# ----------------------------------------------------------------------
def _real_coder_or_skip():
    """``torchac`` or skip: importing it JIT-compiles, which the laptop cannot."""
    from wavear.protocol import make_coder

    try:
        return make_coder()
    except ImportError as exc:  # pragma: no cover - depends on the image
        pytest.skip(str(exc))


def test_torchac_round_trip_and_rate() -> None:
    coder = _real_coder_or_skip()
    n = 3600 * 32  # one finest-scale cell at 720p
    bits, probs = random_case(n, seed=13, lo=0.2, hi=0.98)
    stream = coder.encode(bits, probs)
    assert torch.equal(coder.decode(stream, probs).reshape(-1), bits.reshape(-1))

    p_true = probs.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1)
    ideal_bytes = float(-torch.log2(p_true.clamp_min(1e-12)).sum()) / 8
    assert len(stream) <= ideal_bytes + 64
    assert len(stream) < n / 8  # below the raw packer, and by the ideal above


def test_torchac_degrades_with_confidence() -> None:
    """p -> 1 must make the stream collapse: this is the whole rate argument."""
    coder = _real_coder_or_skip()
    n = 4000
    ones = torch.ones(n)
    sizes = []
    for p in (0.6, 0.9, 0.99, 0.999):
        sizes.append(len(coder.encode(ones, probs_from_p1(torch.full((n,), p)))))
    assert sizes == sorted(sizes, reverse=True), sizes
    assert sizes[-1] * 8 < sizes[0] * 8 / 3
