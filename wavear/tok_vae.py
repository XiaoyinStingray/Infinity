"""Tokenizer-side VAE plumbing: 2D load, per-frame quantize, decode.

PLAN §2.1–§2.2: the main tokenizer stays per-frame (``τ = 1``); the quantizer
is Infinity's multi-scale BSQ, applied **frame by frame** with the 16:9 ladder
(``45x80``, 13 scales).  This module is the only place that touches
``vae.encoder`` / ``vae.quantizer`` / ``vae.decoder`` so the 2D baseline and
the inflated 3D model share one code path.

Three facts from ``infinity/models/bsq_vae`` shape this module (verified
2026-12-07):

1. ``vae_model`` hard-codes ``cnn_type='2d'``; the 3D model is built by
   :mod:`wavear.tok_inflate` from ``AutoEncoder.args``.
2. The 2D decoder **cannot** take a 5D tensor: its ``Upsample`` uses
   ``scale_factor=2`` (int), which would also upsample the temporal axis.
   So 2D encode/decode loop over frames, while 3D encode/decode take 5D.
3. ``MultiScaleBSQ.forward`` with a 5D latent and a ``(1, h, w)`` schedule
   silently interpolates the **temporal** axis to 1 (``F.interpolate`` size
   includes ``t``).  Never hand a multi-frame latent to the quantizer; this
   module always slices a frame first, and :func:`encode_frame` asserts it.

Contract (INTERFACES §2): ``q[cell] = (B, d, h_k, w_k)``,
``bits[cell] = (B, N_k, d_bits)``, ``d = d_bits = 32``, per frame.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Iterable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid import Grid
from .resolution import LADDER_169, ladder
from .token import (
    ClipCodes,
    bits_to_codes,
    check_clip_codes,
    encode_frame,
)

CODEBOOK_DIM = 32
PN = "1M"


# ----------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------
def schedule_169(num_scales: int = 13) -> tuple[tuple[int, int, int], ...]:
    """``(t, h, w)`` per scale for the fixed 16:9 (1280x720) grid.

    ``t`` is always 1: the main tokenizer is per-frame (PLAN §0.3).
    """
    return tuple((1, h, w) for h, w in ladder(num_scales))


def schedule_for(h_div_w: float, num_scales: int = 13, pn: str = "1M") -> tuple[tuple[int, int, int], ...]:
    """Per-frame ``(t, h, w)`` schedule for *any* registered ``h / w``.

    :func:`schedule_169` is the codec's ladder; this one exists for the
    ladder A/B (stock 0.571 = 1344x768 vs our 0.5625 = 1280x720): the 2B was
    pretrained on 0.571, so the test asks whether 16:9 costs us quality.
    """
    from .resolution import scales_for

    return tuple((1, h, w) for _, h, w in scales_for(pn, h_div_w)[:num_scales])


def check_schedule(
    schedule: Iterable[tuple[int, int, int]], *, require_169: bool = False
) -> None:
    """Per-frame (``t == 1``) and positive sizes; optionally the 16:9 finest.

    The 16:9 check is a T0 gate (:func:`assert_schedule_169`), not a property
    of the quantizer: tiny CPU models in unit tests use a 4x4 ladder.
    """
    schedule = tuple(schedule)
    if not schedule:
        raise ValueError("empty scale schedule")
    for k, (t, h, w) in enumerate(schedule):
        if t != 1:
            raise ValueError(
                f"scale {k} has t={t}; the main tokenizer is per-frame (τ=1). "
                "A (t>1) schedule would collapse the temporal axis in the "
                "quantizer's F.interpolate."
            )
        if h < 1 or w < 1:
            raise ValueError(f"scale {k} has invalid size {h}x{w}")
    if require_169 and schedule[-1] != (1, *LADDER_169[-1]):
        raise ValueError(
            f"finest scale is {schedule[-1][1:]}; expected 16:9 "
            f"{LADDER_169[-1]} (INTERFACES §1)"
        )


def assert_schedule_169(schedule: Iterable[tuple[int, int, int]]) -> None:
    """T0 gate: the real 720p ladder, 13 scales, finest ``45x80``."""
    schedule = tuple(schedule)
    check_schedule(schedule, require_169=True)
    if len(schedule) != len(LADDER_169):
        raise ValueError(f"{len(schedule)} scales, expected {len(LADDER_169)} (pn={PN})")


def grid_for(frames: int, h_div_w: float, num_scales: int = 13, pn: str = "1M") -> Grid:
    """The token :class:`~wavear.grid.Grid` matching :func:`schedule_for`."""
    from .grid import Scale

    hws = [(h, w) for _, h, w in schedule_for(h_div_w, num_scales, pn)]
    return Grid(scales=tuple(Scale(i, h, w) for i, (h, w) in enumerate(hws)), frames=frames)


def grid_169(frames: int, num_scales: int = 13) -> Grid:
    """The token :class:`~wavear.grid.Grid` matching :func:`schedule_169`."""
    from .grid import Scale

    hws = ladder(num_scales)
    return Grid(
        scales=tuple(Scale(i, h, w) for i, (h, w) in enumerate(hws)),
        frames=frames,
    )


# ----------------------------------------------------------------------
# loading / auditing
# ----------------------------------------------------------------------
@dataclass
class LoadReport:
    path: str
    loaded: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    ignored: tuple[str, ...] = ()
    allowed_missing: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unexpected

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "loaded": self.loaded,
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "ignored": list(self.ignored),
            "allowed_missing": list(self.allowed_missing),
            "ok": self.ok,
        }


#: checkpoint tensors that do not belong to the inference ``AutoEncoder``.
#: The official VAE training state ships its VGG perceptual loss next to the
#: encoder/decoder; the discriminator and optimizer state live at the top level.
_ALLOWED_UNEXPECTED_PREFIXES = ("perceptual_model.",)


def _filter_missing(present: set[str], loaded: set[str]) -> tuple[str, ...]:
    """Model keys not written by ``load_cnn``, ignoring the quantizer alias.

    ``AutoEncoder`` registers ``self.quantize = self.quantizer``, so the state
    dict lists the quantizer buffer twice (``quantize.lfq.mask`` and
    ``quantizer.lfq.mask``) while the checkpoint only stores ``quantizer.*``.
    """

    def alias(key: str) -> str:
        return "quantizer." + key[len("quantize.") :] if key.startswith("quantize.") else key

    missing = sorted(k for k in present - loaded if alias(k) not in loaded)
    return tuple(missing)


def load_vae_2d(
    path: str,
    *,
    ema: bool = False,
    test_mode: bool = False,
    use_checkpoint: bool = False,
) -> tuple[nn.Module, LoadReport]:
    """Load the frozen Infinity 2D VAE and audit ``missing / unexpected``.

    ``vae_model`` discards the load report from ``load_cnn``, so this function
    redoes the load itself: it builds an **unloaded** model (``vqgan_ckpt={}``)
    and maps the checkpoint with the upstream ``load_cnn``, then compares the
    model's ``state_dict`` keys against the keys that were actually written.
    """
    from infinity.models.bsq_vae.vae import load_cnn, vae_model

    if not isinstance(path, str):
        raise TypeError("path must be a string")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a dict checkpoint, got {type(raw)}")
    key = "ema" if ema else "vae"
    if key not in raw:
        raise KeyError(
            f"{path}: no {key!r} entry; keys={sorted(raw)[:8]} "
            "(pass ema=True for an ema-only checkpoint)"
        )
    source = raw[key]

    model = vae_model(
        {},
        "dynamic",
        CODEBOOK_DIM,
        2**CODEBOOK_DIM,
        test_mode=False,
        patch_size=16,
        encoder_ch_mult=[1, 2, 4, 4, 4],
        decoder_ch_mult=[1, 2, 4, 4, 4],
    )
    model, leftover, loaded_keys = load_cnn(model, dict(source), prefix="", expand=False)

    present = set(model.state_dict())
    loaded = set(loaded_keys)
    missing = _filter_missing(present, loaded)
    allowed: tuple[str, ...] = ()
    leftover_keys = tuple(sorted(leftover))
    ignored = tuple(
        k for k in leftover_keys if k.startswith(_ALLOWED_UNEXPECTED_PREFIXES)
    )
    unexpected = tuple(k for k in leftover_keys if not k.startswith(_ALLOWED_UNEXPECTED_PREFIXES))
    report = LoadReport(
        path=path,
        loaded=len(loaded & present),
        missing=missing,
        unexpected=unexpected,
        ignored=ignored,
        allowed_missing=allowed,
    )

    model.use_checkpoint = use_checkpoint
    model.encoder.use_checkpoint = use_checkpoint
    model.decoder.use_checkpoint = use_checkpoint
    if test_mode:
        model.eval()
        model.requires_grad_(False)
    return model, report


def assert_identity_quantizer(vae: nn.Module, *, codebook_dim: int = CODEBOOK_DIM) -> None:
    """The 720p tokenizer must use plain BSQ (no projection / LN).

    ``wavear.token.encode_frame`` bypasses ``MultiScaleBSQ.forward`` and calls
    ``quantizer.lfq`` directly (to keep the per-frame residual accumulation
    identical to ``flip_requant``).  That is only equivalent while
    ``project_in`` / ``project_out`` / ``layernorm`` are ``Identity``; a
    checkpoint with ``d != codebook_dim`` would otherwise silently disagree.
    """
    quantizer = vae.quantizer
    for name in ("project_in", "project_out", "layernorm"):
        module = getattr(quantizer, name)
        if not isinstance(module, nn.Identity):
            raise AssertionError(
                f"quantizer.{name} is {type(module).__name__}, not Identity; "
                "per-frame encode_frame would skip it"
            )
    lfq = quantizer.lfq
    if lfq.codebook_dims != codebook_dim:
        raise AssertionError(
            f"codebook_dims={lfq.codebook_dims}, expected {codebook_dim}"
        )
    if int(vae.codebook_dim) != codebook_dim:
        raise AssertionError(f"vae.codebook_dim={vae.codebook_dim}, expected {codebook_dim}")


def assert_quantizer_contract(vae: nn.Module) -> None:
    """Shape-level checks that are cheap to get wrong (PLAN §2.1)."""
    quantizer = vae.quantizer
    for name in ("z_interplote_up", "z_interplote_down"):
        if not hasattr(quantizer, name):
            raise AssertionError(f"quantizer has no {name}")
    if quantizer.z_interplote_up not in ("trilinear", "nearest", "nearest-exact"):
        raise AssertionError(f"unexpected up mode {quantizer.z_interplote_up!r}")
    if quantizer.z_interplote_down not in ("area", "nearest", "bilinear"):
        raise AssertionError(f"unexpected down mode {quantizer.z_interplote_down!r}")


# ----------------------------------------------------------------------
# encode / quantize
# ----------------------------------------------------------------------
def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _encoder_forward(encoder, x: torch.Tensor) -> torch.Tensor:
    """Mirror of ``Encoder._forward`` with **per-block** checkpointing.

    The upstream ``use_checkpoint`` wraps the whole encoder in one checkpoint,
    whose recompute peak is a full forward (too large for a 24 GB card at
    720p).  This mirror checkpoints each ResnetBlock / downsample / mid block
    and ignores the unused ``hs`` skip list.  Kept in wavear so ``infinity/``
    stays untouched; outputs are pinned equal to ``encoder(x)`` in the tests.
    """
    import torch.utils.checkpoint as cp

    h = encoder.conv_in(x)
    for i_level in range(encoder.num_resolutions):
        for i_block in range(encoder.num_res_blocks):
            h = cp.checkpoint(
                encoder.down[i_level].block[i_block], h, use_reentrant=False
            )
            if len(encoder.down[i_level].attn) > 0:
                h = encoder.down[i_level].attn[i_block](h)
        if hasattr(encoder.down[i_level], "downsample"):
            h = cp.checkpoint(
                encoder.down[i_level].downsample, h, use_reentrant=False
            )
    h = cp.checkpoint(encoder.mid.block_1, h, use_reentrant=False)
    if encoder.cnn_param["cnn_attention"] == "yes":
        h = encoder.mid.attn_1(h)
    h = cp.checkpoint(encoder.mid.block_2, h, use_reentrant=False)
    h = encoder.norm_out(h)
    h = _swish(h)
    return encoder.conv_out(h)


def _decoder_forward(decoder, z: torch.Tensor) -> torch.Tensor:
    """Mirror of ``Decoder._forward`` with per-block checkpointing."""
    import torch.utils.checkpoint as cp

    h = decoder.conv_in(z)
    h = cp.checkpoint(decoder.mid.block_1, h, use_reentrant=False)
    if decoder.cnn_param["cnn_attention"] == "yes":
        h = decoder.mid.attn_1(h)
    h = cp.checkpoint(decoder.mid.block_2, h, use_reentrant=False)
    for i_level in reversed(range(decoder.num_resolutions)):
        for i_block in range(decoder.num_res_blocks + 1):
            h = cp.checkpoint(
                decoder.up[i_level].block[i_block], h, use_reentrant=False
            )
            if len(decoder.up[i_level].attn) > 0:
                h = decoder.up[i_level].attn[i_block](h)
        if hasattr(decoder.up[i_level], "upsample"):
            h = cp.checkpoint(
                decoder.up[i_level].upsample, h, use_reentrant=False
            )
    h = decoder.norm_out(h)
    h = _swish(h)
    return decoder.conv_out(h)


def _autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _check_frames(frames: torch.Tensor) -> None:
    if frames.ndim != 5:
        raise ValueError(f"frames must be (B,3,T,H,W), got {tuple(frames.shape)}")
    if frames.shape[1] != 3:
        raise ValueError(f"frames must have 3 channels, got {frames.shape[1]}")


def to_bcthw(frames_btchw: torch.Tensor) -> torch.Tensor:
    """``(B,T,3,H,W)`` (``wavear.data.frames_to_float``) -> ``(B,3,T,H,W)``."""
    if frames_btchw.ndim != 5 or frames_btchw.shape[2] != 3:
        raise ValueError(
            f"expected (B,T,3,H,W), got {tuple(frames_btchw.shape)}"
        )
    return frames_btchw.permute(0, 2, 1, 3, 4).contiguous()


def encode_latents(
    vae: nn.Module,
    frames: torch.Tensor,
    *,
    temporal: bool,
    chunk: int = 2,
    autocast_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``(B,3,T,H,W)`` in ``[-1,1]`` -> ``(B,d,T,h,w)`` float32 latents.

    ``temporal=False`` (2D VAE) folds frames into the batch so a clip can be
    encoded in chunks; ``temporal=True`` (inflated 3D VAE) must see the whole
    window at once, because causal temporal convs have no cache API.  Callers
    that need a longer clip must call this per GOP / window.
    """
    _check_frames(frames)
    b, _, t, _, _ = frames.shape
    with _autocast(frames.device, autocast_dtype):
        if temporal:
            if getattr(vae, "use_checkpoint", False) and torch.is_grad_enabled():
                latents = _encoder_forward(vae.encoder, frames)
            else:
                latents = vae.encoder(frames)
            return latents.float()
        flat = frames.permute(0, 2, 1, 3, 4).reshape(b * t, 3, *frames.shape[-2:])
        parts = []
        for i in range(0, flat.shape[0], max(1, chunk)):
            parts.append(vae.encoder(flat[i : i + max(1, chunk)]))
        latents = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    latents = latents.reshape(b, t, latents.shape[1], latents.shape[2], latents.shape[3])
    return latents.permute(0, 2, 1, 3, 4).contiguous().float()


def quantize_latents(
    vae: nn.Module,
    latents: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    *,
    return_residuals: bool = False,
) -> tuple[ClipCodes, list[list[torch.Tensor]] | None]:
    """Quantize every frame independently (PLAN §0.3: per-frame quantizer).

    Returns the :class:`~wavear.token.ClipCodes` plus, optionally, the
    pre-quant residuals per ``(frame, scale)`` for the BSQ entropy term.
    """
    if latents.ndim != 5:
        raise ValueError(
            f"latents must be (B,d,T,h,w); got {tuple(latents.shape)}. "
            "A 4D latent here would silently quantize a clip as one frame."
        )
    check_schedule(schedule)
    q_by_cell: dict[tuple[int, int], torch.Tensor] = {}
    bits_by_cell: dict[tuple[int, int], torch.Tensor] = {}
    residuals: list[list[torch.Tensor]] = []
    for t in range(latents.shape[2]):
        if return_residuals:
            q_list, bits_list, res_list = encode_frame(
                vae.quantizer, latents[:, :, t], schedule, return_residuals=True
            )
            residuals.append(res_list)
        else:
            q_list, bits_list = encode_frame(vae.quantizer, latents[:, :, t], schedule)
        for k, (q, bits) in enumerate(zip(q_list, bits_list)):
            q_by_cell[(k, t)] = q
            bits_by_cell[(k, t)] = bits
    codes = ClipCodes(
        q_by_cell=q_by_cell, bits_by_cell=bits_by_cell, scale_schedule=schedule
    )
    return codes, (residuals if return_residuals else None)


def encode_clip(
    vae: nn.Module,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    *,
    temporal: bool,
    chunk: int = 2,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[ClipCodes, torch.Tensor]:
    """Encode + quantize a whole clip in one call (single GOP, no reset).

    ``autocast_dtype`` matters for memory: a 33-frame 720p clip in fp32 needs a
    14.5 GiB ``torch.cat`` inside the 3D conv and OOMs on 80 GiB.  ``tok_train``
    runs with ``amp=bf16``, so bf16 is the tokenizer's own precision, not a
    downgrade.
    """
    latents = encode_latents(
        vae, frames, temporal=temporal, chunk=chunk, autocast_dtype=autocast_dtype
    )
    codes, _ = quantize_latents(vae, latents, schedule)
    return codes, latents


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------
def up_mode(vae: nn.Module) -> str:
    return getattr(vae.quantizer, "z_interplote_up", "trilinear")


def sum_codes(
    q_frames: list[list[torch.Tensor]],
    schedule: tuple[tuple[int, int, int], ...],
    *,
    k_tx: int | None = None,
    mode: str = "trilinear",
) -> torch.Tensor:
    """Per-frame code-sum at the finest latent scale, ``(B,d,T,h,w)``.

    Mirrors ``BitwiseSelfCorrection.flip_requant``: each scale's ``q`` is
    upsampled to the finest scale and summed.  ``k_tx`` drops scales
    ``>= k_tx`` (the VAE-only rate ladder in :mod:`wavear.tok_ladder`); it does
    **not** implement the AR prefix rule (that lives in :mod:`wavear.ip`).
    """
    check_schedule(schedule)
    if not q_frames:
        raise ValueError("q_frames is empty")
    last = schedule[-1]
    finest = (last[1], last[2])
    frames = []
    for q_list in q_frames:
        acc: torch.Tensor | None = None
        for k, q in enumerate(q_list):
            if k_tx is not None and k >= k_tx:
                continue
            if q.shape[-2:] != finest:
                q = F.interpolate(
                    q.unsqueeze(2), size=(1, *finest), mode=mode
                ).squeeze(2)
            acc = q if acc is None else acc + q
        if acc is None:
            raise ValueError("k_tx drops every scale; the decoder needs at least one")
        frames.append(acc)
    return torch.stack(frames, dim=2).contiguous()


def sum_codes_from_cells(
    codes: ClipCodes,
    *,
    k_tx: int | None = None,
    frames: Iterable[int] | None = None,
) -> torch.Tensor:
    """Same as :func:`sum_codes` but keyed by ``(k, t)`` cells."""
    order = sorted({t for _, t in codes.q_by_cell}) if frames is None else list(frames)
    q_frames = [
        [codes.q_by_cell[(k, t)] for k in range(len(codes.scale_schedule))]
        for t in order
    ]
    return sum_codes(q_frames, codes.scale_schedule, k_tx=k_tx, mode=up_mode_from_codes(codes))


def up_mode_from_codes(codes: ClipCodes) -> str:  # pragma: no cover - trivial
    return "trilinear"


def decode(
    vae: nn.Module,
    codes_summed: torch.Tensor,
    *,
    temporal: bool,
    chunk: int = 2,
    autocast_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``(B,d,T,h,w)`` code-sum -> ``(B,3,T,H,W)`` pixels in ``[-1,1]``."""
    if codes_summed.ndim != 5:
        raise ValueError(
            f"codes_summed must be (B,d,T,h,w), got {tuple(codes_summed.shape)}"
        )
    b, _, t, _, _ = codes_summed.shape
    with _autocast(codes_summed.device, autocast_dtype):
        if temporal:
            if getattr(vae, "use_checkpoint", False) and torch.is_grad_enabled():
                recon = _decoder_forward(vae.decoder, codes_summed)
            else:
                recon = vae.decoder(codes_summed)
        else:
            flat = codes_summed.permute(0, 2, 1, 3, 4).reshape(
                b * t, codes_summed.shape[1], *codes_summed.shape[-2:]
            )
            parts = []
            for i in range(0, flat.shape[0], max(1, chunk)):
                parts.append(vae.decoder(flat[i : i + max(1, chunk)]))
            recon = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            recon = recon.reshape(b, t, 3, *recon.shape[-2:]).permute(0, 2, 1, 3, 4)
    return torch.clamp(recon.float(), -1.0, 1.0)


def bits_to_q(codes: ClipCodes, vae: nn.Module) -> ClipCodes:
    """Rebuild every cell's ``q`` from ``bits`` (decoder side, no encoder).

    The forward path stores ``z + (sign(z) - z).detach()``; this returns
    ``sign(z)``.  They agree up to the straight-through rounding (~1 ULP,
    <= 1e-6 for the 720p VAE); :func:`q_roundtrip_error` reports it.
    """
    q_by_cell = {}
    for (k, t), bits in codes.bits_by_cell.items():
        _, h, w = codes.scale_schedule[k]
        q_by_cell[(k, t)] = bits_to_codes(vae.quantizer, bits, h, w)
    return ClipCodes(
        q_by_cell=q_by_cell,
        bits_by_cell=dict(codes.bits_by_cell),
        scale_schedule=codes.scale_schedule,
    )


def q_roundtrip_error(codes: ClipCodes, vae: nn.Module) -> float:
    """``max |bits_to_q(bits) - q|``; the T0 gate expects <= 1e-6."""
    rebuilt = bits_to_q(codes, vae)
    worst = 0.0
    for cell, q in codes.q_by_cell.items():
        worst = max(worst, float((rebuilt.q_by_cell[cell] - q).abs().max().item()))
    return worst


def check_codes(codes: ClipCodes, frames: int) -> None:
    check_clip_codes(codes, grid_169(frames, len(codes.scale_schedule)))


# ----------------------------------------------------------------------
# GOP chunks (I-frame reset, DESIGN_REPLY §5)
# ----------------------------------------------------------------------
def gop_bounds(frames: int, i_period: int) -> list[tuple[int, int]]:
    """``[start, end)`` per GOP; the first frame of each chunk is an I frame."""
    if frames < 1:
        raise ValueError("frames must be >= 1")
    if i_period < 1:
        raise ValueError("i_period must be >= 1")
    starts = list(range(0, frames, i_period))
    return [(s, min(s + i_period, frames)) for s in starts]


def encode_clip_gop(
    vae: nn.Module,
    frames: torch.Tensor,
    schedule: tuple[tuple[int, int, int], ...],
    *,
    temporal: bool,
    i_period: int,
    chunk: int = 2,
) -> tuple[ClipCodes, torch.Tensor]:
    """Encode a clip in GOP chunks so an I frame never sees the past.

    Each chunk is encoded as a standalone clip: its first frame is the I frame
    and has zero causal context, which makes I ``q/bits`` identical to the 2D
    VAE (DESIGN_REPLY §5).  For ``i_period == frames`` this is one chunk.
    """
    total = frames.shape[2]
    chunks = gop_bounds(total, i_period)
    latents = []
    codes_q: dict[tuple[int, int], torch.Tensor] = {}
    codes_b: dict[tuple[int, int], torch.Tensor] = {}
    for start, end in chunks:
        sub = frames[:, :, start:end]
        h = encode_latents(vae, sub, temporal=temporal, chunk=chunk)
        latents.append(h)
        codes, _ = quantize_latents(vae, h, schedule)
        for (k, t_local), q in codes.q_by_cell.items():
            codes_q[(k, start + t_local)] = q
            codes_b[(k, start + t_local)] = codes.bits_by_cell[(k, t_local)]
    return (
        ClipCodes(
            q_by_cell=codes_q, bits_by_cell=codes_b, scale_schedule=schedule
        ),
        torch.cat(latents, dim=2),
    )


def decode_codes_gop(
    vae: nn.Module,
    codes: ClipCodes,
    *,
    temporal: bool,
    i_period: int,
    k_tx: int | None = None,
    chunk: int = 2,
    autocast_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode a clip GOP by GOP so an I frame cannot read the previous GOP.

    Assumes the clip starts at ``t = 0`` (the I anchor).  A mid-GOP training
    window carries its own context and is decoded by :func:`decode` directly.
    """
    frames = sorted({t for _, t in codes.q_by_cell})
    if not frames or frames[0] != 0:
        raise ValueError(
            f"decode_codes_gop expects a clip from t=0, got frames {frames[:3]}..."
        )
    total = frames[-1] + 1
    recons = []
    for start, end in gop_bounds(total, i_period):
        block = range(start, end)
        summed = sum_codes_from_cells(codes, k_tx=k_tx, frames=block)
        recons.append(
            decode(
                vae,
                summed,
                temporal=temporal,
                chunk=chunk,
                autocast_dtype=autocast_dtype,
            )
        )
    return torch.cat(recons, dim=2)


# ----------------------------------------------------------------------
# bits as bytes (container round-trip; no entropy coder)
# ----------------------------------------------------------------------
def pack_bits(codes: ClipCodes) -> bytes:
    """Pack all transmitted bits into bytes (raw, not a rate)."""
    from .protocol import RawBitCoder

    coder = RawBitCoder()
    parts = []
    for k in range(len(codes.scale_schedule)):
        for t in sorted({t for _, t in codes.bits_by_cell}):
            bits = codes.bits_by_cell[(k, t)]
            parts.append(coder.encode(bits))
    return b"".join(parts)


def unpack_bits(codes: ClipCodes, payload: bytes) -> ClipCodes:
    """Inverse of :func:`pack_bits`; shape comes from ``codes``."""
    from .protocol import RawBitCoder

    coder = RawBitCoder()
    bits_by_cell = {}
    cursor = 0
    for k in range(len(codes.scale_schedule)):
        for t in sorted({t for _, t in codes.bits_by_cell}):
            like = codes.bits_by_cell[(k, t)]
            nbytes = math.ceil(like.numel() / 8)
            chunk = payload[cursor : cursor + nbytes]
            cursor += nbytes
            bits_by_cell[(k, t)] = (
                coder.decode_like(chunk, like).to(like.dtype).reshape(like.shape)
            )
    if cursor != len(payload):
        raise ValueError(f"{len(payload) - cursor} trailing payload bytes")
    return ClipCodes(
        q_by_cell={}, bits_by_cell=bits_by_cell, scale_schedule=codes.scale_schedule
    )
