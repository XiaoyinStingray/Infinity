"""Classic-codec reference on exactly the same pixels/metrics as the AR evals.

Why: "how competitive are we" needs a baseline measured *here* -- same clip, same
17 frames at 720p/16fps, same PSNR/LPIPS/t-LPIPS code.  Quoting published numbers
from a different pipeline would not be honest.

Flow (all inside the container, ffmpeg has libx265):
  source YUV 1080p/120  --fps16,scale720p-->  ref.yuv   (== the GT tensor path)
  ref.yuv --libx265 crf-->  dec.yuv
  ref/dec -> RGB (one identical conversion) -> PSNR / LPIPS / t-LPIPS
bpp = hevc_bytes * 8 / (1280*720*17).
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import torch

FF = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"
UVG = "/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv"
H, W, T = 720, 1280, 17
WORK = os.environ.get("WORK", "/tmp/hevc_baseline")
CRFS = [int(x) for x in os.environ.get("CRFS", "24,28,32,36,40").split(",")]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_ref(src: str, out: str, source_h: int, source_w: int, fps_in: float) -> None:
    run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{source_w}x{source_h}",
         "-r", str(fps_in), "-i", src,
         "-vf", f"fps=16,scale={W}:{H}:flags=bicubic,setsar=1",
         "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "yuv420p", out])


def yuv_to_rgb(path: str) -> torch.Tensor:
    """(T,3,H,W) uint8 RGB through one identical ffmpeg conversion."""
    png_dir = path + "_png"
    os.makedirs(png_dir, exist_ok=True)
    run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
         "-i", path, "-pix_fmt", "rgb24", os.path.join(png_dir, "f%03d.png")])
    from PIL import Image

    arr = []
    for i in range(T):
        img = np.asarray(Image.open(os.path.join(png_dir, f"f{i + 1:03d}.png")).convert("RGB"))
        arr.append(img.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arr)).float().div_(255.0)


def main() -> int:
    os.makedirs(WORK, exist_ok=True)
    ref = os.path.join(WORK, "ref.yuv")
    make_ref(UVG, ref, 1080, 1920, 120)

    from wavear.eval_metrics import _PerceptualBundle

    lpips = _PerceptualBundle(device="cuda")
    gt = yuv_to_rgb(ref).permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1  # (1,3,T,H,W)

    print("| codec | crf | bpp | PSNR | LPIPS | t-LPIPS |")
    print("|---|---|---|---|---|---|")
    for crf in CRFS:
        hevc = os.path.join(WORK, f"crf{crf}.hevc")
        dec = os.path.join(WORK, f"crf{crf}.yuv")
        run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
             "-i", ref, "-c:v", "libx265", "-crf", str(crf), "-preset", "medium",
             "-x265-params", "log-level=none", "-f", "hevc", hevc])
        run([FF, "-y", "-i", hevc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
        bpp = os.path.getsize(hevc) * 8 / (W * H * T)
        rec = yuv_to_rgb(dec).permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1
        psnr = float(10 * torch.log10(4.0 / ((rec - gt) ** 2).mean()))
        lp = float(lpips.lpips(rec, gt).mean())
        tl = float(lpips.t_lpips(rec, gt).mean())
        print(f"| x265 | {crf} | {bpp:.5f} | {psnr:.2f} | {lp:.4f} | {tl:.4f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
