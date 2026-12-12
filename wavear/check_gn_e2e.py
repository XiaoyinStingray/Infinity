"""End-to-end check: does the chunked GroupNorm change the pixels?

The T3 encoder cannot run at T=17 on a 24 GiB card without it (7.47 GiB in one
allocation), and in bf16 the chunked version differs from torch by ~1 ulp.  This
measures what that ulp does to the *output*: same codes, decode twice.

    python -m wavear.check_gn_e2e          (inside the container, needs a GPU)

Prints max|Δ| / mean|Δ| between the two reconstructions plus PSNR, and LPIPS when
the package is importable (the venv site-packages has it).
"""

from __future__ import annotations

import os
import sys

import torch

from wavear import tok_vae, vae_mem
from wavear.data import decode_yuv_clip, frames_to_float
from wavear.tokenizer import load_tokenizer

UVG = "/gdata1/zhaojy/datasets/test/UVG/Beauty_1920x1080_120fps_420_8bit_YUV.yuv"
E = "/gdata1/zhaojy/exp/ProjectInfinity"
TOK = f"{E}/tokenizer/t3_v1/r07/ckpt_step20000.pth"
FRAMES = int(os.environ.get("FRAMES", "3"))
H, W = 720, 1280


def main() -> int:
    import json

    model_args = json.loads(open(f"{E.rsplit('/ar', 1)[0]}/../tasks/Infinity/wavear/pbs/model_args_2b.json").read())         if False else json.loads(open("/ghome/zhaojy/tasks/InfinityEval/wavear/pbs/model_args_2b.json").read())
    tok = load_tokenizer(
        model_args["vae_path"],
        vae_type=model_args.get("vae_type", 32),
        ckpt=TOK,
        chunk=2,
        device="cuda",
    )
    vae = tok.vae
    vae.to(torch.bfloat16)

    frames_u8 = decode_yuv_clip(
        UVG, FRAMES, source_height=1080, source_width=1920, source_fps=120,
        fps=16, height=H, width=W,
        ffmpeg="/gdata1/zhaojy/tools/ffmpeg/ffmpeg",
    )
    frames = frames_to_float(frames_u8, "cuda")
    schedule = tok_vae.schedule_169(13)
    codes = tok.encode(frames, schedule)
    code_sums = tok_vae.sum_codes(
        [[codes.q_by_cell[(k, t)] for k in range(13)] for t in range(FRAMES)], schedule
    )
    print(f"[e2e] clip={FRAMES} frames, code_sum {tuple(code_sums.shape)} "
          f"dtype={code_sums.dtype}, peak so far "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    # reference: stock torch group_norm
    code_sums = code_sums.to(torch.bfloat16)
    recon_ref = tok_vae.decode(vae, code_sums, temporal=True).float()
    torch.cuda.empty_cache()

    # chunked: the memory fix
    chunk = int(os.environ.get("CHUNK", "1"))
    vae_mem.patch(chunk)
    print(f"[e2e] chunked group_norm chunk={chunk}")
    recon_chunk = tok_vae.decode(vae, code_sums, temporal=True).float()
    vae_mem.unpatch()
    torch.cuda.empty_cache()

    d = (recon_chunk - recon_ref).abs()
    mse = d.square().mean().item()
    psnr = 10 * torch.log10(torch.tensor(4.0 / max(mse, 1e-20))).item()  # data range [-1,1]
    print(f"[e2e] max|Δ| = {d.max().item():.3e}   mean|Δ| = {d.mean().item():.3e}")
    print(f"[e2e] PSNR(chunked vs fp32-reference) = {psnr:.2f} dB")

    try:
        import lpips  # noqa: PLC0415

        net = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        def flat(x):  # (B,C,T,H,W) -> (B*T,C,h,w)
            b_, c_, t_, h_, w_ = x.shape
            y = x.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_)
            return torch.nn.functional.interpolate(y, size=(256, 448), mode="bilinear")

        a, b = flat(recon_ref), flat(recon_chunk)
        with torch.no_grad():
            lp = net(a.clamp(-1, 1), b.clamp(-1, 1)).mean().item()
        print(f"[e2e] LPIPS(chunked vs fp32-reference) = {lp:.6f}")
    except Exception as exc:  # pragma: no cover - optional
        print(f"[e2e] LPIPS skipped: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
