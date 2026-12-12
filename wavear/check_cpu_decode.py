"""How slow is the 3D decoder on the CPU?  Decides whether T=17 can be evaluated
on a 24 GiB card by decoding off-GPU (the alternative is a chunked-decode contract
from the tokenizer group)."""
import os
import time

import torch

from wavear import tok_vae
from wavear.data import decode_yuv_clip, frames_to_float
from wavear.tokenizer import load_tokenizer

E = "/gdata1/zhaojy/exp/ProjectInfinity"
UVG = "/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv"


def main() -> int:
    import json

    args = json.loads(open("/ghome/zhaojy/tasks/InfinityEval/wavear/pbs/model_args_2b.json").read())
    tok = load_tokenizer(args["vae_path"], vae_type=32, ckpt=f"{E}/tokenizer/t3_v1/r07/ckpt_step20000.pth",
                         chunk=2, device="cuda")
    vae = tok.vae.to(torch.bfloat16)
    schedule = tok_vae.schedule_169(13)
    for frames in (3, 6):
        u8 = decode_yuv_clip(UVG, frames, source_height=1080, source_width=1920,
                             source_fps=120, fps=16, height=720, width=1280,
                             ffmpeg="/gdata1/zhaojy/tools/ffmpeg/ffmpeg")
        codes = tok.encode(frames_to_float(u8, "cuda"), schedule)
        cs = tok_vae.sum_codes(
            [[codes.q_by_cell[(k, t)] for k in range(13)] for t in range(frames)], schedule
        ).to(torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.time()
        out = tok_vae.decode(vae, cs, temporal=True).float()
        torch.cuda.synchronize()
        gpu_s = time.time() - t0
        vae.to("cpu").float()
        cs_cpu = cs.cpu().float()
        t0 = time.time()
        out_cpu = tok_vae.decode(vae, cs_cpu, temporal=True).float()
        cpu_s = time.time() - t0
        d = (out_cpu.cuda() - out).abs().max().item()
        print(f"[cpu-decode] T={frames}: GPU {gpu_s:.1f}s  CPU {cpu_s:.1f}s  "
              f"max|Δ|={d:.3e}  (x17 ~= {cpu_s * 17 / frames / 60:.1f} min)", flush=True)
        vae.to("cuda").bfloat16()
        del out, out_cpu
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
