"""Per-frame PSNR + best temporal shift for an existing eval dir.

If the I frame (t=0) is fine but the P frames collapse, the pixels are aligned and
the problem is content/generation.  If a 1-frame shift buys +8 dB, the eval's GT
and recon are temporally offset and every number for that clip is suspect.
"""
from __future__ import annotations

import json
import os
import sys

import torch

E = "/gdata1/zhaojy/exp/ProjectInfinity/ar/v1_720p_probe"
UVG = "/gdata1/zhaojy/datasets/test/UVG"


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * torch.log10(torch.tensor(4.0)).item() - 10 * torch.log10(max(mse, 1e-12))


def main() -> int:
    from wavear.data import decode_yuv_clip

    root, clip = sys.argv[1], sys.argv[2]
    rec = torch.load(os.path.join(root, "recon.pt"), map_location="cpu").float()  # (1,3,T,H,W)
    meta = json.load(open(os.path.join(root, "meta.json")))
    t = int(meta["frames"])
    gt = decode_yuv_clip(
        os.path.join(UVG, f"{clip}_1920x1080_120fps_420_8bit_YUV.yuv"), t,
        source_height=1080, source_width=1920, source_fps=120, fps=16,
        height=int(meta["height"]), width=int(meta["width"]),
        ffmpeg="/gdata1/zhaojy/tools/ffmpeg/ffmpeg",
    ).float() / 255.0 * 2 - 1  # (T,3,H,W)
    gt = gt.permute(1, 0, 2, 3).unsqueeze(0)
    if rec.shape != gt.shape:
        print(f"SHAPE MISMATCH recon {tuple(rec.shape)} gt {tuple(gt.shape)}")
        return 1
    per = [psnr(rec[:, :, i], gt[:, :, i]) for i in range(t)]
    print(f"[{clip}] per-frame PSNR: " + " ".join(f"{p:.1f}" for p in per))
    print(f"[{clip}] I(0)={per[0]:.2f}  P1..={sum(per[1:]) / max(len(per) - 1, 1):.2f}  "
          f"overall={psnr(rec, gt):.2f}")
    for shift in (-2, -1, 1, 2):
        a = rec[:, :, max(0, shift):t + min(0, shift)]
        b = gt[:, :, max(0, -shift):t + min(0, -shift)]
        print(f"[{clip}] shift {shift:+d}: PSNR {psnr(a, b):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
