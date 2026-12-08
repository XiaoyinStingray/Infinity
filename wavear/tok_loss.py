"""T3 / T4 tokenizer losses (PLAN §2.2, §2.3; DESIGN_REPLY §1–§2).

T3-v1 is deliberately lean::

    L = λ_rec L1 + λ_perc LPIPS + λ_t L_temporal

``L_GAN`` / ``L_LeCAM`` are **not implemented** and raise if requested: the
repository has no VAE discriminator, and the official Infinity training code
is not available (DESIGN_REPLY §1).  ``L_comit`` is also unavailable (BSQ has
no codebook; the repo zeroes it), while ``L_entropy`` uses the repo's own
``lfq.soft_entropy_loss`` with the BSQ formula (DESIGN_REPLY §2).

Temporal consistency is ``LPIPS(Δrecon/2, Δgt/2) + w_lat · ||Δz_rec - Δz_gt||²``
plus the pixel L1 of the differences.  The difference-image form keeps motion:
plain ``LPIPS(rec_t, rec_{t-1})`` would reward a static reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

from .tok_metrics import Perceptual


@dataclass
class TokLossWeights:
    rec: float = 1.0
    perc: float = 0.0
    temporal_l1: float = 0.0
    temporal_perc: float = 0.0
    temporal_latent: float = 0.0
    entropy: float = 0.0
    entropy_gamma: float = 1.0
    dists: float = 0.0
    #: must stay 0 in T3-v1; kept for an explicit config error
    gan: float = 0.0
    lecam: float = 0.0

    def check(self) -> None:
        if self.gan or self.lecam:
            raise NotImplementedError(
                "T3-v1 does not implement GAN/LeCAM (DESIGN_REPLY §1): the "
                "repository has no VAE discriminator and the official training "
                "code is unavailable.  Set gan=lecam=0 and record the deviation "
                "in RESULT."
            )


# ----------------------------------------------------------------------
# reconstruction / perception
# ----------------------------------------------------------------------
def rec_loss(gt: torch.Tensor, rec: torch.Tensor, *, kind: str = "l1") -> torch.Tensor:
    if gt.shape != rec.shape:
        raise ValueError(f"rec shape {tuple(rec.shape)} != gt {tuple(gt.shape)}")
    if kind == "l1":
        return (gt - rec).abs().mean()
    if kind == "l2":
        return (gt - rec).pow(2).mean()
    raise ValueError(f"unknown reconstruction loss {kind!r}")


def perceptual_loss(
    gt: torch.Tensor, rec: torch.Tensor, perceptual: Perceptual | None
) -> torch.Tensor:
    if perceptual is None:
        raise ValueError("perceptual loss requested without a Perceptual metric")
    return perceptual(rec, gt)


# ----------------------------------------------------------------------
# temporal consistency
# ----------------------------------------------------------------------
def _pair_mask(gop_mask: torch.Tensor | None, batch: int, pairs: int) -> torch.Tensor:
    if gop_mask is None:
        return torch.ones(batch, pairs, dtype=torch.bool)
    if gop_mask.shape != (batch, pairs):
        raise ValueError(f"gop_mask must be {(batch, pairs)}, got {tuple(gop_mask.shape)}")
    return gop_mask.bool()


def temporal_loss(
    gt: torch.Tensor,
    rec: torch.Tensor,
    *,
    perceptual: Perceptual | None = None,
    gop_mask: torch.Tensor | None = None,
    latent_gt: torch.Tensor | None = None,
    latent_rec: torch.Tensor | None = None,
    w_l1: float = 1.0,
    w_perc: float = 1.0,
    w_latent: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Temporal consistency on adjacent frames, restricted to GOP-internal pairs.

    ``gop_mask[b, i] == False`` drops the pair ``(i, i+1)`` for sample ``b``
    (e.g. the pair that crosses an I frame).  LPIPS is evaluated on the
    selected pairs only, so a masked pair cannot leak into the loss.

    ``latent_gt`` / ``latent_rec`` must be in the same space.  ``train_step``
    passes the encoder feature and the per-frame code-sum (both ``d``-dim at
    the finest scale); that is a **consistency** term, not a reconstruction
    target (review 2026-12-07, P2-9).
    """
    if gt.shape != rec.shape or gt.ndim != 5:
        raise ValueError(f"need matching (B,3,T,H,W), got {tuple(gt.shape)} / {tuple(rec.shape)}")
    if gt.shape[2] < 2:
        raise ValueError("temporal loss needs at least 2 frames")
    mask = _pair_mask(gop_mask, gt.shape[0], gt.shape[2] - 1).to(gt.device)
    out: dict[str, torch.Tensor] = {}
    zero = gt.new_zeros(())

    if w_l1:
        d_gt = gt[:, :, 1:] - gt[:, :, :-1]
        d_rec = rec[:, :, 1:] - rec[:, :, :-1]
        per_pair = (d_rec - d_gt).abs().mean(dim=(1, 3, 4))
        out["temporal_l1"] = (per_pair * mask).sum() / mask.sum().clamp_min(1)
    else:
        out["temporal_l1"] = zero

    if w_perc:
        if perceptual is None:
            raise ValueError("temporal perceptual loss requested without LPIPS")
        idx = mask.nonzero(as_tuple=False)
        if idx.numel() == 0:
            out["temporal_perc"] = zero
        else:
            b = idx[:, 0]
            i = idx[:, 1]
            d_gt = (gt[b, :, i + 1] - gt[b, :, i]) / 2
            d_rec = (rec[b, :, i + 1] - rec[b, :, i]) / 2
            out["temporal_perc"] = perceptual(d_rec, d_gt)
    else:
        out["temporal_perc"] = zero

    if w_latent:
        if latent_gt is None or latent_rec is None:
            raise ValueError("w_latent > 0 requires latent_gt / latent_rec")
        if latent_gt.shape != latent_rec.shape:
            raise ValueError("latent_gt / latent_rec shape mismatch")
        d_gt = latent_gt[:, :, 1:] - latent_gt[:, :, :-1]
        d_rec = latent_rec[:, :, 1:] - latent_rec[:, :, :-1]
        per_pair = (d_rec - d_gt).pow(2).mean(dim=(1, 3, 4))
        out["temporal_latent"] = (per_pair * mask).sum() / mask.sum().clamp_min(1)
    else:
        out["temporal_latent"] = zero

    out["temporal"] = w_l1 * out["temporal_l1"] + w_perc * out["temporal_perc"] + w_latent * out["temporal_latent"]
    return out


def gop_pair_mask(frames: int, i_period: int, *, device=None, batch: int = 1) -> torch.Tensor:
    """``(B, T-1)`` True for pairs inside the same GOP (I reset, §5)."""
    if frames < 2:
        raise ValueError("frames must be >= 2")
    mask = torch.zeros(batch, frames - 1, dtype=torch.bool, device=device)
    for start, end in _gop_bounds(frames, i_period):
        lo = max(start, 0)
        hi = end - 1  # pair (t, t+1) with t+1 < end
        if hi > lo:
            mask[:, lo:hi] = True
    return mask


def _gop_bounds(frames: int, i_period: int):
    for start in range(0, frames, i_period):
        yield start, min(start + i_period, frames)


# ----------------------------------------------------------------------
# BSQ entropy (REPO lfq, not a new formula)
# ----------------------------------------------------------------------
def entropy_loss(
    lfq,
    residuals_per_frame: list[list[torch.Tensor]],
    *,
    gamma: float = 1.0,
) -> dict[str, torch.Tensor]:
    """``mean_scales(per_sample_entropy - gamma * codebook_entropy)``.

    ``residuals_per_frame[f][k]`` is the pre-quant residual ``(B,d,1,h,w)``
    from :func:`wavear.token.encode_frame`.  ``soft_entropy_loss`` expects
    ``(..., codebook_dims)``, so the channel axis moves last.  Returns the
    component terms for logging; the caller applies the weight.
    """
    if not residuals_per_frame:
        raise ValueError("no residuals")
    if not hasattr(lfq, "soft_entropy_loss"):
        raise NotImplementedError(
            "lfq has no soft_entropy_loss; set entropy=0 and record it "
            "(DESIGN_REPLY §2)"
        )
    per_sample: list[torch.Tensor] = []
    codebook: list[torch.Tensor] = []
    for frame in residuals_per_frame:
        for residual in frame:
            z = residual.permute(0, 2, 3, 4, 1).reshape(-1, residual.shape[1])
            p, c, _ = lfq.soft_entropy_loss(z)
            per_sample.append(p)
            codebook.append(c)
    ps = torch.stack(per_sample).mean()
    cb = torch.stack(codebook).mean()
    term = ps - gamma * cb
    return {"entropy_per_sample": ps, "entropy_codebook": cb, "entropy": term}


# ----------------------------------------------------------------------
# explicitly unimplemented (fail loudly, never silently zero)
# ----------------------------------------------------------------------
def commitment_loss(*args, **kwargs) -> torch.Tensor:
    raise NotImplementedError(
        "BSQ has no codebook; the repo's BSQ.forward zeroes commitment "
        "(DESIGN_REPLY §2).  Set the commitment weight to 0 and record it."
    )


def gan_loss(*args, **kwargs) -> torch.Tensor:
    raise NotImplementedError(
        "T3-v1 has no discriminator (DESIGN_REPLY §1); T3-v2 needs the official "
        "Infinity VAE training code."
    )


def lecam_loss(*args, **kwargs) -> torch.Tensor:
    raise NotImplementedError(
        "T3-v1 has no LeCAM discriminator (DESIGN_REPLY §1); T3-v2 needs the "
        "official Infinity VAE training code."
    )


# ----------------------------------------------------------------------
# combined T3 loss
# ----------------------------------------------------------------------
@dataclass
class LossTerms:
    total: torch.Tensor
    parts: dict[str, float] = field(default_factory=dict)


def tok3_loss(
    gt: torch.Tensor,
    rec: torch.Tensor,
    *,
    weights: TokLossWeights,
    perceptual: Perceptual | None = None,
    gop_mask: torch.Tensor | None = None,
    latent_gt: torch.Tensor | None = None,
    latent_rec: torch.Tensor | None = None,
    lfq=None,
    residuals_per_frame: list[list[torch.Tensor]] | None = None,
) -> LossTerms:
    weights.check()
    total = gt.new_zeros(())
    parts: dict[str, float] = {}

    if weights.rec:
        value = rec_loss(gt, rec)
        total = total + weights.rec * value
        parts["rec"] = float(value.detach().item())
    if weights.perc:
        value = perceptual_loss(gt, rec, perceptual)
        total = total + weights.perc * value
        parts["perc"] = float(value.detach().item())
    if weights.temporal_l1 or weights.temporal_perc or weights.temporal_latent:
        terms = temporal_loss(
            gt,
            rec,
            perceptual=perceptual,
            gop_mask=gop_mask,
            latent_gt=latent_gt,
            latent_rec=latent_rec,
            w_l1=weights.temporal_l1,
            w_perc=weights.temporal_perc,
            w_latent=weights.temporal_latent,
        )
        total = total + terms["temporal"]
        for key in ("temporal_l1", "temporal_perc", "temporal_latent"):
            parts[key] = float(terms[key].detach().item())
    if weights.entropy:
        if lfq is None or residuals_per_frame is None:
            raise ValueError("entropy weight > 0 requires lfq and residuals")
        terms = entropy_loss(lfq, residuals_per_frame, gamma=weights.entropy_gamma)
        total = total + weights.entropy * terms["entropy"]
        parts["entropy"] = float(terms["entropy"].detach().item())
        parts["entropy_per_sample"] = float(terms["entropy_per_sample"].detach().item())
        parts["entropy_codebook"] = float(terms["entropy_codebook"].detach().item())
    if not parts:
        raise ValueError("all loss weights are zero")
    parts["total"] = float(total.detach().item())
    return LossTerms(total=total, parts=parts)
