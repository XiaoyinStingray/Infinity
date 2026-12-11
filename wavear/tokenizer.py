"""Tokenizer handle for AR training/eval: 2D VAE or the frozen T3-20k package.

``PLAN_r03`` pins one tokenizer package (``docs/groups/tokenizer/DELIVERABLE.md``:
``tok-t3v1-20k-r07``) and forbids mixing packages, so everything the AR does
(encode / decode) goes through this single object and records the pin
(path + sha256 + commit) next to the metrics.

The T3 package is the *inflated 3D* model at ``tau=1``: it is built from the 2D
VAE architecture, the 2D weights are copied into the last temporal slice
(``wavear.tok_inflate``) and the fine-tuned state is loaded strictly.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from . import tok_vae
from .token import ClipCodes


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Tokenizer:
    """Frozen tokenizer + the codec-level helpers the AR needs."""

    vae: nn.Module
    temporal: bool
    kind: str = "2d"
    ckpt: str | None = None
    sha256: str | None = None
    chunk: int = 2
    amp: str = "bf16"  # matches tok_train's amp; fp32 costs ~2x encoder memory
    extra: dict = field(default_factory=dict)

    @property
    def amp_dtype(self):
        if self.amp == "bf16":
            return torch.bfloat16
        if self.amp == "fp32":
            return None
        raise ValueError(f"amp must be bf16/fp32, got {self.amp!r}")

    def encode(self, pixels_btchw: torch.Tensor, schedule) -> ClipCodes:
        """``(B,T,3,H,W)`` in [-1,1] -> :class:`ClipCodes` (per-frame quantizer)."""
        if pixels_btchw.ndim != 5:
            raise ValueError(
                f"pixels must be (B,T,3,H,W), got {tuple(pixels_btchw.shape)}"
            )
        frames = tok_vae.to_bcthw(pixels_btchw)
        with torch.no_grad():
            codes, _ = tok_vae.encode_clip(
                self.vae, frames, schedule, temporal=self.temporal,
                chunk=self.chunk, autocast_dtype=self.amp_dtype,
            )
        return codes

    def ensure(self, device: str = "cuda") -> None:
        """Bring the VAE back to the GPU (it is parked on CPU between steps)."""
        if next(self.vae.parameters()).device.type != torch.device(device).type:
            self.vae.to(device)

    def offload(self) -> None:
        """Park the VAE on CPU: ~4 GiB of the 80 GiB card during AR training.

        The tokenizer is used once per step (encode) and once per val (decode);
        the AR itself never touches it, and Gate-1 showed the card is within
        ~1 GiB of the ceiling.
        """
        if next(self.vae.parameters()).device.type != "cpu":
            self.vae.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def decode(self, codes_summed: torch.Tensor) -> torch.Tensor:
        """``(B,d,T,h,w)`` code-sum -> ``(B,3,T,H,W)`` in [-1,1]."""
        return tok_vae.decode(
            self.vae, codes_summed, temporal=self.temporal,
            autocast_dtype=self.amp_dtype,
        )

    def describe(self) -> dict:
        return {
            "tokenizer": self.kind,
            "tokenizer_ckpt": self.ckpt,
            "tokenizer_sha256": self.sha256,
            "tokenizer_temporal": bool(self.temporal),
            "tokenizer_chunk": int(self.chunk),
            "tokenizer_amp": self.amp,
            **self.extra,
        }


def save_inflated_package(vae_path: str, out_path: str) -> str:
    """Build the *un-finetuned* inflated 3D VAE and save it in package format.

    The T3 package is "2D VAE -> inflate -> load the fine-tuned state", so this
    reproduces the container exactly (with the 2D weights in the last temporal
    slice).  It is what the loader / drift / eval paths are smoke-tested with
    before the 20k checkpoint is released; it is NOT a usable tokenizer.
    """
    from .tok_inflate import build_vae_3d, inflate_args, load_inflated

    vae2d, report = tok_vae.load_vae_2d(vae_path, test_mode=True)
    if not report.ok:
        raise RuntimeError(f"2D VAE load failed: {report.as_dict()}")
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=False)
    load_inflated(vae2d, vae3d)
    torch.save({"model": vae3d.state_dict(), "step": 0, "fake": True}, out_path)
    return out_path


def load_tokenizer(
    vae_path: str,
    *,
    vae_type: int = 32,
    ckpt: str | None = None,
    chunk: int = 2,
    device: str = "cuda",
    require_sha256: str | None = None,
    amp: str = "bf16",
) -> Tokenizer:
    """Load the frozen tokenizer (``ckpt=None`` -> the stock 2D VAE)."""
    if not ckpt:
        from .infinity_trunk import load_vae

        vae = load_vae(vae_path, vae_type)
        vae.eval()
        vae.requires_grad_(False)
        return Tokenizer(vae=vae, temporal=False, kind="2d", chunk=chunk, amp=amp)

    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"tokenizer checkpoint not found: {ckpt}")

    from .tok_inflate import build_vae_3d, inflate_args, load_inflated, set_temporal_chunk

    vae2d, report = tok_vae.load_vae_2d(vae_path, test_mode=True)
    if not report.ok:
        raise RuntimeError(f"2D VAE load failed: {report.as_dict()}")
    args3d = inflate_args(vae2d.args, use_checkpoint=True)
    vae3d = build_vae_3d(args3d, trainable=False).to(device)
    inflate = load_inflated(vae2d, vae3d)
    n_chunk = set_temporal_chunk(vae3d, chunk)

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    # strict=True is the missing=0 / unexpected=0 gate: a silent key mismatch
    # here would train the AR on codes from a half-random tokenizer.
    vae3d.load_state_dict(state, strict=True)
    digest = sha256_file(ckpt)
    if require_sha256 and digest != require_sha256:
        raise RuntimeError(
            f"tokenizer sha256 mismatch: {digest} != pinned {require_sha256}"
        )
    vae3d.eval()
    vae3d.requires_grad_(False)
    return Tokenizer(
        vae=vae3d,
        temporal=True,
        kind="t3",
        ckpt=ckpt,
        sha256=digest,
        chunk=chunk,
        amp=amp,
        extra={
            "inflate": inflate.as_dict(),
            "temporal_chunk_patched": int(n_chunk),
            "tokenizer_step": int(blob.get("step", 0)) if isinstance(blob, dict) else 0,
        },
    )
