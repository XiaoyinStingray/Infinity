"""Memory-lean ``GroupNorm`` for the inflated 3D VAE (evaluation only).

Why this exists
---------------
``flux_vqgan`` normalises 5-D features ``(B, C, T, H, W)``.  PyTorch's
``group_norm`` upcasts the whole tensor to fp32 and allocates one buffer of that
size, so at 720p / T=17 the finest stage wants

    17 * 128 * 720 * 1280 * 4 B = 7.47 GiB

in a single allocation -- measured three times on a 24 GiB card, and it is the
reason a T=17 clip cannot be encoded there (total ~27 GiB).  ``T`` is not a
batch axis for this op, so chunking it is exact: this module streams over T in
two passes (stats, then normalise) and keeps only one chunk of fp32 alive.

Opt-in via ``WAVEAR_GROUPNORM_CHUNK=<frames>``; only ``F.group_norm`` changes.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

# captured at import, before any patch, so the fallback can never recurse
_TORCH_GROUP_NORM = F.group_norm
_PATCHED = False


def _chunked_group_norm(
    input: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    chunk: int = 2,
) -> torch.Tensor:
    """GroupNorm with the sample axis streamed: exact, but no full-size fp32 buffer.

    4-D ``(N, C, H, W)``: chunk ``N``.  ``flux_vqgan`` folds the temporal axis
    into N for "spatial" norms, which is how a T=17 clip becomes one
    ``(17, 128, 720, 1280)`` op and asks for 7.47 GiB at once.
    5-D ``(B, C, T, H, W)``: chunk ``T``.
    """
    dim = input.dim()
    if dim == 4:
        n, c, h, w = input.shape
        if n <= chunk:
            return _TORCH_GROUP_NORM(input, num_groups, weight, bias, eps)
        per = c // num_groups
        mean = torch.empty(n, num_groups, dtype=torch.float32, device=input.device)
        inv = torch.empty_like(mean)
        for i in range(0, n, chunk):
            flat = input[i : i + chunk].to(torch.float32).reshape(-1, num_groups, per * h * w)
            count = flat.shape[-1]
            tot = flat.sum(-1).double()
            tot_sq = flat.square().sum(-1).double()
            mean[i : i + chunk] = (tot / count).float()
            var = (tot_sq / count - (tot / count).square()).clamp_min_(0.0).float()
            inv[i : i + chunk] = torch.rsqrt(var + eps)
        w4 = weight.reshape(1, c, 1, 1) if weight is not None else None
        b4 = bias.reshape(1, c, 1, 1) if bias is not None else None
        out = torch.empty_like(input)
        for i in range(0, n, chunk):
            y = input[i : i + chunk].to(torch.float32)
            y = y.reshape(-1, num_groups, per * h * w)
            y = (y - mean[i : i + chunk].reshape(-1, num_groups, 1)) * inv[
                i : i + chunk
            ].reshape(-1, num_groups, 1)
            y = y.reshape(-1, c, h, w)
            if w4 is not None:
                y = y * w4
            if b4 is not None:
                y = y + b4
            out[i : i + chunk] = y.to(input.dtype)
        return out

    if dim != 5 or input.shape[2] <= chunk:
        return _TORCH_GROUP_NORM(input, num_groups, weight, bias, eps)

    b, c, t, h, w = input.shape
    per = c // num_groups
    total = torch.zeros(b, num_groups, dtype=torch.float64, device=input.device)
    total_sq = torch.zeros_like(total)
    for i in range(0, t, chunk):
        x = input[:, :, i : i + chunk].to(torch.float32).reshape(b, num_groups, -1)
        total += x.sum(-1).double()
        total_sq += x.square().sum(-1).double()
    count = per * t * h * w
    mean = (total / count).float().reshape(b, num_groups, 1, 1, 1, 1)
    var = (total_sq / count - (total / count).square()).clamp_min_(0.0).float()
    inv = torch.rsqrt(var + eps).reshape(b, num_groups, 1, 1, 1, 1)
    w5 = weight.reshape(1, c, 1, 1, 1) if weight is not None else None
    b5 = bias.reshape(1, c, 1, 1, 1) if bias is not None else None
    out = torch.empty_like(input)
    for i in range(0, t, chunk):
        y = input[:, :, i : i + chunk].to(torch.float32)
        y = y.reshape(b, num_groups, per, -1, h, w)
        y = ((y - mean) * inv).reshape(b, c, -1, h, w)
        if w5 is not None:
            y = y * w5
        if b5 is not None:
            y = y + b5
        out[:, :, i : i + chunk] = y.to(input.dtype)
    return out


def patch(chunk: int | None = None) -> int:
    """Install the chunked op.  ``chunk`` <= 0 disables.  Returns the chunk used."""
    global _PATCHED
    if chunk is None:
        chunk = int(os.environ.get("WAVEAR_GROUPNORM_CHUNK", "0") or 0)
    if chunk <= 0 or _PATCHED:
        return chunk
    F.group_norm = lambda input, num_groups, weight=None, bias=None, eps=1e-5: _chunked_group_norm(
        input, num_groups, weight, bias, eps, chunk=chunk
    )
    _PATCHED = True
    return chunk


def unpatch() -> None:
    global _PATCHED
    if _PATCHED:
        F.group_norm = _TORCH_GROUP_NORM
        _PATCHED = False


# ---------------------------------------------------------------------------
# Temporal-chunked nearest upsample
# ---------------------------------------------------------------------------
_UPSAMPLE_CHUNK = 0


def patch_upsample(chunk: int | None = None) -> int:
    """Stream the 3D decoder's ``F.interpolate`` over T.

    ``Upsample.forward`` runs ``interpolate(x, (1,2,2), 'nearest')`` on the whole
    clip.  Nearest upsampling is *per frame*, so chunking T is exact -- and at
    T=17 / 720p that single call allocates ~4 GiB, which is the last wall on a
    24 GiB card.  Returns the chunk size (0 = disabled).
    """
    global _UPSAMPLE_CHUNK
    if chunk is None:
        chunk = int(os.environ.get("WAVEAR_UPSAMPLE_CHUNK", "0") or 0)
    if chunk <= 0 or _UPSAMPLE_CHUNK:
        return _UPSAMPLE_CHUNK or chunk

    from infinity.models.bsq_vae.flux_vqgan import Upsample

    original = Upsample.forward

    def forward(self, x):  # noqa: ANN001
        sf = self.scale_factor
        if (
            x.dim() != 5
            or getattr(self, "use_pxsl", False)
            or x.shape[2] <= chunk
            or not isinstance(sf, tuple)
        ):
            return original(self, x)
        b, c, t, h, w = x.shape
        st, sh, sw = sf
        out = torch.empty(
            (b, c, int(t * st), int(h * sh), int(w * sw)),
            dtype=x.dtype,
            device=x.device,
        )
        for i in range(0, t, chunk):
            out[:, :, i : i + chunk] = F.interpolate(
                x[:, :, i : i + chunk], scale_factor=sf, mode="nearest"
            )
        return self.conv(out)

    Upsample.forward = forward
    _UPSAMPLE_CHUNK = int(chunk)
    return _UPSAMPLE_CHUNK


# ---------------------------------------------------------------------------
# In-place temporal concatenation for the 3D Conv
# ---------------------------------------------------------------------------
_CONV_INPLACE = False


def patch_conv_inplace(enabled: bool | None = None) -> bool:
    """Write each temporal slice straight into the output buffer.

    ``Conv.forward`` collects the per-slice outputs in a list and then
    ``torch.cat``s them, so the peak is 2x the output (7.47 GiB for the decoder's
    finest stage at T=17) -- and the CPU fallback it tries on OOM moves the same
    tensor back to the GPU, which cannot help.  Preallocating and filling the
    buffer in place halves the peak and is numerically identical (same conv
    calls, same order).
    """
    global _CONV_INPLACE
    if enabled is None:
        enabled = os.environ.get("WAVEAR_CONV_INPLACE", "1") == "1"
    if not enabled or _CONV_INPLACE:
        return _CONV_INPLACE

    from infinity.models.bsq_vae.conv import Conv

    original = Conv.forward

    def forward(self, x):  # noqa: ANN001
        if self.cnn_type != "3d" or x.dim() != 5:
            return original(self, x)
        step = self.slice_seq_len + self.stride[0] - 1
        if x.shape[2] <= self.slice_seq_len:
            return original(self, x)

        out = None
        cursor = 0
        for i in range(0, x.shape[2], step):
            st, en = i, min(i + self.slice_seq_len, x.shape[2])
            piece = x[:, :, st:en]
            if i == 0:
                piece = F.pad(piece, (self.padding[2], self.padding[2],
                                      self.padding[1], self.padding[1],
                                      self.padding[0], 0))
            else:
                pad0 = self.kernel_size[0] - 1
                piece = F.pad(piece, (self.padding[2], self.padding[2],
                                      self.padding[1], self.padding[1],
                                      pad0, 0))
                piece[:, :, :pad0,
                      self.padding[1]:piece.shape[-2] - self.padding[1],
                      self.padding[2]:piece.shape[-1] - self.padding[2]] += x[:, :, i - pad0:i]
            y = self.conv(piece)
            if out is None:
                out = torch.empty(
                    (y.shape[0], y.shape[1], x.shape[2] // 1, y.shape[3], y.shape[4]),
                    dtype=y.dtype,
                    device=y.device,
                ) if self.stride[0] == 1 else None
                if out is None:  # temporal stride 2: fall back to the list form
                    return original(self, x)
            out[:, :, cursor:cursor + y.shape[2]] = y
            cursor += y.shape[2]
        return out[:, :, :cursor]

    Conv.forward = forward
    _CONV_INPLACE = True
    return True
