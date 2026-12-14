"""Bitstream header and container (PLAN §4.1, DESIGN_REPLY D6/D7).

No entropy coder here on purpose: rANS is not written from scratch (owner
decision 2026-12-06; the old-cluster image ships a prebuilt one).  This module
fixes *what is in the stream* and leaves a narrow ``Encoder``/``Decoder``
interface so the real coder can be dropped in later without touching the
container.

Field list is exactly DESIGN_REPLY D7:

```text
I/P flag per frame, G (i_period), k_tx, ref distances (derived from the GOP
structure, not stored), gen_mode, null/caption flag, has_correction,
actual H x W, mask_id
```

Reference distances are deliberately **not** stored: the GOP structure plus
``i_period`` determines them (PLAN §4.1 "参考选择由 GOP 结构决定").
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Protocol

import torch

from .grid import Grid
from .ip import IPPlan

MAGIC = b"WAR2"
VERSION = 2

FLAG_HAS_CORRECTION = 1 << 0
FLAG_CAPTION = 1 << 1
FLAG_GEN_ARGMAX = 1 << 2
FLAG_HAS_I_MASK = 1 << 3
#: payload is arithmetic-coded per transmitted cell instead of raw bits (r04 M4)
FLAG_ENTROPY_AC = 1 << 4
#: which AC implementation produced it (same math, different byte layout)
FLAG_AC_PYTHON = 1 << 5
#: r05: the payload stores residual bits ``d = b XOR b_prev`` on P frames; the
#: decoder reconstructs ``b`` before anything else looks at it.  Memory-side
#: ``ClipCodes.bits/q`` stay absolute, so every downstream tool is unaffected.
FLAG_RESIDUAL_BITS = 1 << 6

MASK_IDS = ("a2", "ben")
GEN_MODES = ("argmax",)

_HEADER_FMT = "<4sBBHHHBBHHBB"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 20 bytes


@dataclass(frozen=True)
class Header:
    """Everything a decoder needs before touching payload bytes."""

    frames: int
    scales: int
    k_tx: int
    i_period: int
    height: int
    width: int
    vae_type: int = 32
    d_bits: int = 32
    mask_id: str = "ben"
    gen_mode: str = "argmax"
    has_correction: bool = False
    caption: bool = False
    entropy_ac: bool = False
    ac_python: bool = False
    residual_bits: bool = False
    i_flags: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        if self.mask_id not in MASK_IDS:
            raise ValueError(f"mask_id must be one of {MASK_IDS}, got {self.mask_id!r}")
        if self.gen_mode not in GEN_MODES:
            raise ValueError(f"gen_mode must be one of {GEN_MODES}, got {self.gen_mode!r}")
        if not 0 <= self.k_tx <= self.scales:
            raise ValueError(f"k_tx must be in [0, {self.scales}], got {self.k_tx}")
        if self.frames < 1 or self.scales < 1:
            raise ValueError("frames and scales must be >= 1")
        if self.height < 1 or self.width < 1:
            raise ValueError("height and width must be >= 1")
        if self.i_flags and len(self.i_flags) != self.frames:
            raise ValueError(
                f"i_flags has {len(self.i_flags)} entries, expected {self.frames}"
            )

    # ------------------------------------------------------------------
    @classmethod
    def for_plan(
        cls,
        plan: IPPlan,
        grid: Grid,
        *,
        height: int,
        width: int,
        mask_id: str = "ben",
        vae_type: int = 32,
        d_bits: int = 32,
        caption: bool = False,
        has_correction: bool = False,
    ) -> "Header":
        return cls(
            frames=plan.frames,
            scales=grid.num_scales,
            k_tx=plan.k_tx,
            i_period=plan.resolved_i_period,
            height=height,
            width=width,
            vae_type=vae_type,
            d_bits=d_bits,
            mask_id=mask_id,
            gen_mode="argmax",
            has_correction=has_correction,
            caption=caption,
            i_flags=tuple(plan.is_i(t) for t in range(plan.frames)),
        )

    @property
    def pixels_per_frame(self) -> int:
        return self.height * self.width

    def bpp(self, total_bits: float) -> float:
        """``total_bits / (H * W * T)`` (INTERFACES §5)."""
        return total_bits / (self.pixels_per_frame * self.frames)

    def i_frame_indices(self) -> tuple[int, ...]:
        return tuple(t for t, flag in enumerate(self.i_flags) if flag)

    def ref_distance(self, t: int) -> int | None:
        """Frames back to the nearest I frame; ``None`` on an I frame."""
        if not self.i_flags:
            return t % self.i_period if t % self.i_period else None
        for back in range(1, t + 1):
            if self.i_flags[t - back]:
                return back
        return None

    # ------------------------------------------------------------------
    def to_bytes(self) -> bytes:
        flags = 0
        if self.has_correction:
            flags |= FLAG_HAS_CORRECTION
        if self.caption:
            flags |= FLAG_CAPTION
        if self.gen_mode == "argmax":
            flags |= FLAG_GEN_ARGMAX
        flags |= FLAG_HAS_I_MASK
        if self.entropy_ac:
            flags |= FLAG_ENTROPY_AC
        if self.ac_python:
            flags |= FLAG_AC_PYTHON
        if self.residual_bits:
            flags |= FLAG_RESIDUAL_BITS

        head = struct.pack(
            _HEADER_FMT,
            MAGIC,
            VERSION,
            MASK_IDS.index(self.mask_id),
            flags,
            self.frames,
            self.i_period,
            self.scales,
            self.k_tx,
            self.height,
            self.width,
            self.vae_type,
            self.d_bits,
        )
        return head + _pack_flags(self.i_flags)

    @classmethod
    def from_bytes(cls, data: bytes) -> tuple["Header", int]:
        if len(data) < _HEADER_SIZE:
            raise ValueError(f"header needs {_HEADER_SIZE} bytes, got {len(data)}")
        (
            magic,
            version,
            mask_index,
            flags,
            frames,
            i_period,
            scales,
            k_tx,
            height,
            width,
            vae_type,
            d_bits,
        ) = struct.unpack(_HEADER_FMT, data[:_HEADER_SIZE])
        if magic != MAGIC:
            raise ValueError(f"bad magic {magic!r}, expected {MAGIC!r}")
        if version != VERSION:
            raise ValueError(f"unsupported version {version}, expected {VERSION}")
        if mask_index >= len(MASK_IDS):
            raise ValueError(f"bad mask_id index {mask_index}")
        if not flags & FLAG_HAS_I_MASK:
            raise ValueError("stream has no I/P flag mask")
        if not flags & FLAG_GEN_ARGMAX:
            raise ValueError("only gen_mode=argmax streams are supported")

        i_count = math.ceil(frames / 8)
        tail = data[_HEADER_SIZE:]
        if len(tail) < i_count:
            raise ValueError(f"i_flags needs {i_count} bytes, got {len(tail)}")
        i_flags = _unpack_flags(tail[:i_count], frames)

        header = cls(
            frames=frames,
            scales=scales,
            k_tx=k_tx,
            i_period=i_period,
            height=height,
            width=width,
            vae_type=vae_type,
            d_bits=d_bits,
            mask_id=MASK_IDS[mask_index],
            gen_mode="argmax",
            has_correction=bool(flags & FLAG_HAS_CORRECTION),
            caption=bool(flags & FLAG_CAPTION),
            entropy_ac=bool(flags & FLAG_ENTROPY_AC),
            ac_python=bool(flags & FLAG_AC_PYTHON),
            residual_bits=bool(flags & FLAG_RESIDUAL_BITS),
            i_flags=i_flags,
        )
        return header, _HEADER_SIZE + i_count


def _pack_flags(i_flags: tuple[bool, ...]) -> bytes:
    out = bytearray(math.ceil(len(i_flags) / 8))
    for i, flag in enumerate(i_flags):
        if flag:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def _unpack_flags(data: bytes, frames: int) -> tuple[bool, ...]:
    return tuple(bool(data[i // 8] & (1 << (i % 8))) for i in range(frames))


# ----------------------------------------------------------------------
# container
# ----------------------------------------------------------------------
@dataclass
class Bitstream:
    """Header + payload + named side channels (all bytes count towards bpp)."""

    header: Header
    payload: bytes = b""
    side: dict[str, bytes] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        header_bytes = self.header.to_bytes()
        side_items = sorted(self.side.items())
        parts = [
            struct.pack("<I", len(header_bytes)),
            header_bytes,
            struct.pack("<B", len(side_items)),
        ]
        for name, blob in side_items:
            name_bytes = name.encode("utf-8")
            if len(name_bytes) > 255:
                raise ValueError(f"side channel name too long: {name!r}")
            parts.append(struct.pack("<B", len(name_bytes)))
            parts.append(name_bytes)
            parts.append(struct.pack("<I", len(blob)))
            parts.append(blob)
        parts.append(struct.pack("<I", len(self.payload)))
        parts.append(self.payload)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Bitstream":
        if len(data) < 4:
            raise ValueError("stream too short")
        (header_len,) = struct.unpack("<I", data[:4])
        cursor = 4
        header, used = Header.from_bytes(data[cursor : cursor + header_len])
        if used != header_len:
            raise ValueError(
                f"header length mismatch: declared {header_len}, parsed {used}"
            )
        cursor += header_len
        if cursor >= len(data):
            raise ValueError("stream ends before the side-channel table")
        (n_side,) = struct.unpack("<B", data[cursor : cursor + 1])
        cursor += 1
        side: dict[str, bytes] = {}
        for _ in range(n_side):
            (name_len,) = struct.unpack("<B", data[cursor : cursor + 1])
            cursor += 1
            name = data[cursor : cursor + name_len].decode("utf-8")
            cursor += name_len
            (blob_len,) = struct.unpack("<I", data[cursor : cursor + 4])
            cursor += 4
            side[name] = data[cursor : cursor + blob_len]
            cursor += blob_len
        (payload_len,) = struct.unpack("<I", data[cursor : cursor + 4])
        cursor += 4
        payload = data[cursor : cursor + payload_len]
        cursor += payload_len
        if cursor != len(data):
            raise ValueError(f"{len(data) - cursor} trailing bytes in the stream")
        return cls(header=header, payload=payload, side=side)

    def total_bytes(self) -> int:
        return len(self.to_bytes())

    def audit(self) -> dict[str, object]:
        """Numbers required by AGENTS §7.5 / INTERFACES §5."""
        return {
            "bitstream_bytes": self.total_bytes(),
            "payload_bytes": len(self.payload),
            "header_bytes": len(self.header.to_bytes()),
            "side_bytes": {name: len(blob) for name, blob in self.side.items()},
            "frames": self.header.frames,
            "height": self.header.height,
            "width": self.header.width,
            "k_tx": self.header.k_tx,
            "mask_id": self.header.mask_id,
        }


# ----------------------------------------------------------------------
# coder interface (rANS comes later; this is the seam)
# ----------------------------------------------------------------------
class Encoder(Protocol):
    def encode(self, symbols: torch.Tensor, probabilities: torch.Tensor) -> bytes: ...


class Decoder(Protocol):
    def decode(self, stream: bytes, probabilities: torch.Tensor) -> torch.Tensor: ...


class RawBitCoder:
    """Packs bits into bytes and back; **ignores probabilities**.

    This is plumbing for round-trip tests of the container, not an entropy
    coder: ``bitstream_bytes`` from it is a byte count, not a rate.  The real
    coder (rANS) plugs into :class:`Encoder` / :class:`Decoder` later.
    """

    def encode(self, bits: torch.Tensor, probabilities: torch.Tensor | None = None) -> bytes:
        import numpy as np

        flat = bits.reshape(-1).to(torch.uint8).cpu().numpy()
        return np.packbits(flat).tobytes()

    def decode(self, stream: bytes, probabilities: torch.Tensor | None = None) -> torch.Tensor:
        import numpy as np

        data = np.frombuffer(stream, dtype=np.uint8)
        return torch.from_numpy(np.unpackbits(data).copy()).to(torch.bool)

    def decode_like(self, stream: bytes, like: torch.Tensor) -> torch.Tensor:
        flat = self.decode(stream)
        return flat[: like.numel()].reshape(like.shape)


# ----------------------------------------------------------------------
# probability quantisation (shared by every coder, so encoder == decoder)
# ----------------------------------------------------------------------
PROB_BITS = 12
PROB_ONE = 1 << 16  # CDF universe (torchac's int16 normalised format)
PROB_STEP = PROB_ONE >> PROB_BITS


def quantize_prob(p1: torch.Tensor, bits: int = PROB_BITS) -> torch.Tensor:
    """``p(bit=1)`` -> int32 CDF step in ``[step, 65536 - step]``.

    Both sides of a real coder must agree bit for bit, and they do not: the
    encoder scores a whole frame's transmitted cells in one pass while the
    decoder must score one scale at a time (scale k's probabilities need scale
    <k's *decoded* codes).  Those two sums agree in exact arithmetic and differ
    by ~1e-3 in bf16, which is enough to move a symbol across a bin boundary and
    desync the whole stream.  Snapping to a 12-bit grid first is what makes the
    stream robust; ``p`` is clamped away from 0/1 so no symbol is uncodable.
    """
    levels = 1 << int(bits)
    step = PROB_ONE >> int(bits)
    q = (p1.detach().float().clamp(0.0, 1.0) * levels).round().clamp(1, levels - 1)
    return (q * step).to(torch.int32)


class TorchACBitCoder:
    """``torchac`` (prebuilt, ships with the cluster image) behind a 2-symbol API.

    ``encode`` / ``decode`` take a ``(N, 2)`` probability tensor and ``(N,)``
    bits, i.e. one *cell* at a time: see :func:`pack_cell_chunks` for why a cell
    (not the whole payload) is the framing unit.
    """

    def __init__(self, prob_bits: int = PROB_BITS) -> None:
        import torchac  # the only coder: never imported on a machine without it

        self._ac = torchac
        self.prob_bits = int(prob_bits)

    def _cdf(self, probabilities: torch.Tensor) -> torch.Tensor:
        # torchac stores C+1 CDF endpoints per symbol row (the classic
        # cumulative array plus the terminal), reads them as uint16 through an
        # int16 view, and *hardcodes* the last interval to 0x10000.  For a
        # binary alphabet that is exactly [0, p0, terminal]: symbol 0 is
        # [0, p0) and symbol 1 is [p0, 0x10000).  Two columns silently reads
        # past the row (max_symbol becomes 0, symbol 1 is no longer "last"),
        # which decodes to all zeros -- hence the explicit third column.
        probs = probabilities.detach().float().reshape(-1, 2).cpu()
        p1 = quantize_prob(probs[:, 1], self.prob_bits)
        p0 = PROB_ONE - p1
        n = p0.shape[0]
        cdf = torch.stack(
            [
                torch.zeros(n, dtype=torch.int32),
                p0.to(torch.int32),
                torch.full((n,), PROB_ONE - 1, dtype=torch.int32),
            ],
            dim=-1,
        )  # (N, 3)
        return cdf.to(torch.int16)  # uint16 bit pattern, by design

    def encode(self, symbols: torch.Tensor, probabilities: torch.Tensor) -> bytes:
        sym = symbols.detach().reshape(-1).cpu().to(torch.int16)
        return self._ac.encode_int16_normalized_cdf(self._cdf(probabilities), sym)

    def decode(self, stream: bytes, probabilities: torch.Tensor) -> torch.Tensor:
        out = self._ac.decode_int16_normalized_cdf(self._cdf(probabilities), stream)
        return out.reshape(-1).to(torch.bool)


def make_coder() -> TorchACBitCoder:
    """The one entropy coder.  Raises (with the fix) if the image lacks it."""
    try:
        return TorchACBitCoder()
    except Exception as exc:  # pragma: no cover - depends on the image
        # `import torchac` JIT-compiles a C++ extension on first use: a missing
        # compiler or a missing wheel both land here, and both mean "no coder".
        raise ImportError(
            "entropy coding needs a usable `torchac` (the cluster image has the "
            "wheel at /gdata1/zhaojy/pylib/wheels and compiles it in ~10 s the "
            f"first time; the CPU laptop has neither): {exc}"
        ) from exc


# ----------------------------------------------------------------------
# per-cell payload framing
# ----------------------------------------------------------------------
# An arithmetic stream is not self-delimiting, and the decoder must decode one
# scale at a time (scale k's probabilities need scale <k's decoded codes).  One
# self-contained stream per transmitted cell costs 2 bytes per cell (~280 bytes
# on a 17-frame k8 clip) and keeps the decoder a plain loop.
def pack_cell_chunks(chunks: list[bytes]) -> bytes:
    out = bytearray()
    out += struct.pack("<H", len(chunks))
    for chunk in chunks:
        if len(chunk) > 0xFFFF:
            raise ValueError(f"cell stream is {len(chunk)} bytes, framing is u16")
        out += struct.pack("<H", len(chunk))
        out += chunk
    return bytes(out)


def unpack_cell_chunks(payload: bytes, count: int) -> list[bytes]:
    if len(payload) < 2:
        raise ValueError("AC payload is missing its cell count")
    (declared,) = struct.unpack("<H", payload[:2])
    if declared != count:
        raise ValueError(f"AC payload declares {declared} cells, expected {count}")
    cursor = 2
    out: list[bytes] = []
    for index in range(count):
        if cursor + 2 > len(payload):
            raise ValueError(f"AC payload truncated at cell {index}")
        (size,) = struct.unpack("<H", payload[cursor : cursor + 2])
        cursor += 2
        chunk = payload[cursor : cursor + size]
        if len(chunk) != size:
            raise ValueError(f"AC cell {index} declares {size} bytes, got {len(chunk)}")
        cursor += size
        out.append(chunk)
    if cursor != len(payload):
        raise ValueError(f"{len(payload) - cursor} trailing bytes in the AC payload")
    return out
