"""Tiny CPU-only 2D/3D AutoEncoder pair for tokenizer contract tests.

The real VAE needs the 1.5 GB checkpoint and CUDA; these tests pin the
*structure* instead: 3D inflation (last temporal slice), T=1 equivalence,
causality and the per-frame q/bits contract.  Channels/kernels are small but
the module tree is the same one used at 720p.
"""

from __future__ import annotations

import argparse

import torch

from infinity.models.bsq_vae.flux_vqgan import AutoEncoder

#: 3 levels with patch_size=4 -> 2 downsamples / 2 upsamples (16x16 <-> 4x4).
TINY_SCHEDULE: tuple[tuple[int, int, int], ...] = ((1, 1, 1), (1, 2, 2), (1, 4, 4))


def tiny_args(
    cnn_type: str = "2d",
    *,
    patch_size: int = 4,
    codebook_dim: int = 8,
    base_ch: int = 32,
    use_checkpoint: bool = False,
    use_pxsf: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        cnn_type=cnn_type,
        temporal_patch_size=1,
        conv_in_out_2d="no",
        conv_inner_2d="no",
        res_conv_2d="no",
        cnn_attention="no",
        cnn_norm_axis="spatial",
        base_ch=base_ch,
        encoder_ch_mult=[1, 2, 2],
        decoder_ch_mult=[1, 2, 2],
        num_res_blocks=1,
        codebook_dim=codebook_dim,
        patch_size=patch_size,
        use_checkpoint=use_checkpoint,
        use_vae=False,
        use_freq_dec=False,
        use_pxsf=use_pxsf,
        z_drop=0.0,
        gan_feat_weight=0.0,
        video_perceptual_weight=0.0,
        recon_loss_type="l1",
        l1_weight=1.0,
        kl_weight=0.0,
        lfq_weight=0.0,
        image_gan_weight=0.0,
        video_gan_weight=0.0,
        perceptual_weight=0.0,
        flux_weight=0.0,
        cycle_weight=0.0,
        cycle_feat_weight=0.0,
        cycle_gan_weight=0.0,
        quantizer_type="MultiScaleBSQ",
        codebook_size=2**codebook_dim,
        entropy_loss_weight=0.1,
        diversity_gamma=1.0,
        preserve_norm=False,
        ln_before_quant=False,
        ln_init_by_sqrt=False,
        commitment_loss_weight=0.25,
        new_quant=True,
        use_decay_factor=False,
        mask_out=False,
        use_stochastic_depth=False,
        drop_rate=0.0,
        schedule_mode="dynamic",
        keep_first_quant=False,
        keep_last_quant=False,
        remove_residual_detach=False,
        use_out_phi=False,
        use_out_phi_res=False,
        random_flip=False,
        flip_prob=0.5,
        flip_mode="stochastic",
        max_flip_lvl=1,
        random_flip_1lvl=False,
        flip_lvl_idx=None,
        drop_when_test=False,
        drop_lvl_idx=None,
        drop_lvl_num=0,
        encoder_dtype="fp32",
        precision="fp32",
        vqgan_ckpt=None,
        ema="no",
    )


def tiny_2d(*, trainable: bool = False) -> AutoEncoder:
    model = AutoEncoder(tiny_args("2d"))
    model.train(trainable)
    model.requires_grad_(trainable)
    return model


def tiny_pair(*, trainable: bool = False):
    """Return ``(vae2d, vae3d, report)`` with the 2D weights inflated."""
    from wavear.tok_inflate import build_vae_3d, inflate_args, load_inflated

    vae2d = tiny_2d(trainable=False)
    args3d = inflate_args(vae2d.args, use_checkpoint=False)
    vae3d = build_vae_3d(args3d, trainable=False)
    report = load_inflated(vae2d, vae3d)
    vae3d.eval()
    if trainable:
        vae3d.requires_grad_(True)
    return vae2d, vae3d, report


def rand_frames(batch: int = 1, frames: int = 4, size: int = 16) -> torch.Tensor:
    return torch.randn(batch, 3, frames, size, size)
