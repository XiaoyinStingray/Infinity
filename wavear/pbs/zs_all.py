"""Zero-suffix (= ProGVC truncation) LPIPS for every eval dir: the real baseline."""
import json, os, sys, torch
from wavear import tok_vae, vae_mem
vae_mem.patch(1); vae_mem.patch_upsample(1); vae_mem.patch_conv_inplace()
from wavear.data import decode_yuv_clip
from wavear.eval_metrics import _PerceptualBundle
from wavear.tokenizer import load_tokenizer

A = json.loads(open("/ghome/zhaojy/tasks/InfinityEval/wavear/pbs/model_args_2b.json").read())
tok = load_tokenizer(A["vae_path"], vae_type=32,
                     ckpt="/gdata1/zhaojy/exp/ProjectInfinity/tokenizer/t3_v1/r07/ckpt_step20000.pth",
                     chunk=2, device="cuda")
tok.vae.to(torch.bfloat16)
sched = tok_vae.schedule_169(13)
per = _PerceptualBundle(device="cuda")
UVG = "/gdata1/zhaojy/datasets/test/UVG"
root = sys.argv[1]
gt_cache = {}

print("| clip | k_tx | trunc LPIPS | trunc t-LPIPS |")
print("|---|---|---|---|")
for name in sorted(os.listdir(root), key=lambda s: (s.split("_k")[0], int(s.split("_k")[1]) if "_k" in s else 0)):
    d = os.path.join(root, name)
    if not os.path.isfile(os.path.join(d, "cells.pt")):
        continue
    clip, _, kk = name.rpartition("_k")
    ktx = int(kk)
    cells = torch.load(os.path.join(d, "cells.pt"), map_location="cpu")
    q = cells["q"]
    m = json.load(open(os.path.join(d, "meta.json")))
    T = int(m["frames"])
    if clip not in gt_cache:
        g = decode_yuv_clip(os.path.join(UVG, f"{clip}_1920x1080_120fps_420_8bit_YUV.yuv"), T,
                            source_height=1080, source_width=1920, source_fps=120, fps=16,
                            height=int(m["height"]), width=int(m["width"]),
                            ffmpeg="/gdata1/zhaojy/tools/ffmpeg/ffmpeg").float() / 255.0 * 2 - 1
        gt_cache[clip] = g.permute(1, 0, 2, 3).unsqueeze(0).cuda()
    gt = gt_cache[clip]
    frames = [[q[(k, t)].float() if (t == 0 or k < ktx) else torch.zeros_like(q[(k, t)]).float()
               for k in range(13)] for t in range(T)]
    cs = tok_vae.sum_codes(frames, sched).cuda().to(torch.bfloat16)
    rec = tok_vae.decode(tok.vae, cs, temporal=True).float()
    lp = per.lpips(rec[:, :, 1:], gt[:, :, 1:]).mean().item()
    tl = per.t_lpips(rec[:, :, 1:], gt[:, :, 1:]).mean().item()
    print(f"| {clip} | {ktx} | {lp:.4f} | {tl:.4f} |", flush=True)
    del rec, cs, frames
    torch.cuda.empty_cache()
