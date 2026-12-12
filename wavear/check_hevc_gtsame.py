"""Two quick checks on the x265 comparison.

1. Does my baseline's GT go through the *same* pixel path as the eval's?
   (`decode_yuv_clip` one-pass vs my scale-to-yuv then yuv->rgb two-pass.)
2. x265 at lower CRF, so it can be compared against our image-codec point (k13).
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import torch

FF = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"
CLIP = os.environ.get("CLIP", "Beauty")
UVG = f"/gdata1/zhaojy/datasets/test/UVG/{CLIP}_1920x1080_120fps_420_8bit_YUV.yuv"
H, W, T = 720, 1280, 17
WORK = "/tmp/hevc_gt"
CRFS = [int(x) for x in os.environ.get("CRFS", "24,28,32").split(",")]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def rgb_from_yuv(path):
    cmd = [FF, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
           "-i", path, "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    a = np.frombuffer(raw, dtype=np.uint8).reshape(T, H, W, 3)
    return torch.from_numpy(a.copy()).permute(0, 3, 1, 2).float() / 255.0  # (T,3,H,W)


def main() -> int:
    os.makedirs(WORK, exist_ok=True)
    from wavear.data import decode_yuv_clip

    # (1) eval's own GT path
    gt_eval = decode_yuv_clip(UVG, T, source_height=1080, source_width=1920,
                              source_fps=120, fps=16, height=H, width=W,
                              ffmpeg=FF).float() / 255.0  # (T,3,H,W) uint8->0..1
    # (2) my baseline's GT path
    ref = os.path.join(WORK, "ref.yuv")
    run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "120",
         "-i", UVG, "-vf", f"fps=16,scale={W}:{H}:flags=bicubic,setsar=1",
         "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "yuv420p", ref])
    gt_base = rgb_from_yuv(ref)
    print(f"[check] GT path difference: max|Δ|={(gt_eval - gt_base).abs().max():.4f} "
          f"mean|Δ|={(gt_eval - gt_base).abs().mean():.6f} (unit range)")

    from wavear.eval_metrics import _PerceptualBundle

    per = _PerceptualBundle(device="cuda")
    gt = gt_eval.permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1
    gt_b = gt_base.permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1
    print(f"[check] GT variants: LPIPS of GT_base vs GT_eval = "
          f"{float(per.lpips(gt_b, gt).mean()):.4f} (how much the two GT paths differ "
          f"in the metric itself)")
    print("| codec | crf | bpp | PSNR | LPIPS | t-LPIPS | LPIPS(GT_base) |")
    print("|---|---|---|---|---|---|---|")
    for crf in CRFS:
        hevc = os.path.join(WORK, f"c{crf}.hevc")
        dec = os.path.join(WORK, f"c{crf}.yuv")
        run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
             "-i", ref, "-c:v", "libx265", "-crf", str(crf), "-preset", "medium",
             "-x265-params", "log-level=none", "-f", "hevc", hevc])
        run([FF, "-y", "-i", hevc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
        bpp = os.path.getsize(hevc) * 8 / (W * H * T)
        rec = rgb_from_yuv(dec).permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1
        psnr = float(10 * torch.log10(4.0 / ((rec - gt) ** 2).mean()))
        lp_eval = float(per.lpips(rec, gt).mean())
        lp_base = float(per.lpips(rec, gt_b).mean())
        print(f"| x265 | {crf} | {bpp:.5f} | {psnr:.2f} | "
              f"{lp_eval:.4f} | {float(per.t_lpips(rec, gt).mean()):.4f} | {lp_base:.4f} |",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
