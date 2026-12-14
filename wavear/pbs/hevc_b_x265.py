"""x265 reference on HEVC-B: same 17 frames, same 720p/16fps pixels, same metrics."""
import json, os, subprocess
import numpy as np, torch
from wavear.data import decode_yuv_clip
from wavear.eval_metrics import _PerceptualBundle

FF = "/gdata1/zhaojy/tools/ffmpeg/ffmpeg"
B = "/gdata1/zhaojy/datasets/test/HEVC/B"
W, H, T = 1280, 720, 17
CRFS = [28, 32, 36]
WORK = "/gdata1/zhaojy/tmp/hevcb"
os.makedirs(WORK, exist_ok=True)
per = _PerceptualBundle(device="cuda")

def yuv_to_rgb_t(path):
    cmd = [FF, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
           "-i", path, "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(T, H, W, 3).copy()
    return torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0

print("| clip | crf | bpp | PSNR | LPIPS | t-LPIPS | DISTS |")
print("|---|---|---|---|---|---|---|")
for f in sorted(os.listdir(B)):
    if not f.endswith(".yuv"):
        continue
    name = f[:-4]
    fps = int(name.rsplit("_", 1)[-1].replace("fps", ""))
    clip = name.rsplit("_", 2)[0]
    src = os.path.join(B, f)
    ref = os.path.join(WORK, f"{clip}.yuv")
    if not os.path.isfile(ref):
        subprocess.run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080",
                        "-r", str(fps), "-i", src, "-vf", f"fps=16,scale={W}:{H}:flags=bicubic,setsar=1",
                        "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "yuv420p", ref],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    gt = (yuv_to_rgb_t(ref).permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1)
    for crf in CRFS:
        hevc = os.path.join(WORK, f"{clip}_c{crf}.hevc")
        dec = os.path.join(WORK, f"{clip}_c{crf}.yuv")
        subprocess.run([FF, "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "16",
                        "-i", ref, "-c:v", "libx265", "-crf", str(crf), "-preset", "medium",
                        "-x265-params", "log-level=none", "-f", "hevc", hevc],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([FF, "-y", "-i", hevc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        bpp = os.path.getsize(hevc) * 8 / (W * H * T)
        rec = (yuv_to_rgb_t(dec).permute(1, 0, 2, 3).unsqueeze(0).cuda() * 2 - 1)
        psnr = float(10 * torch.log10(4.0 / ((rec - gt) ** 2).mean()))
        ds = per.dists_score(rec, gt)
        ds = float(ds.mean()) if ds is not None else float("nan")
        print("| %s | %d | %.5f | %.2f | %.4f | %.4f | %.4f |" % (
            clip, crf, bpp, psnr, float(per.lpips(rec, gt).mean()),
            float(per.t_lpips(rec, gt).mean()), ds), flush=True)
        os.remove(hevc); os.remove(dec)
