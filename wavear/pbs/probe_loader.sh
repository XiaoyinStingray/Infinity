#!/bin/bash
# Loader smoke on G121: decode one progvc720 clip, run the VAE only.
# No AR forward (that is what needs 80G); this fits 24G and validates the
# ffmpeg path, the windowing, the VAE encode and the q/bits shapes.
set -u
set -o pipefail
REPO=/ghome/zhaojy/tasks/Infinity
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
/opt/conda/bin/python3 - <<'PY'
import json, os, time
import torch

from wavear.data import ClipSampler, decode_clip, frames_to_float, freeze_split, list_clips, load_split
from wavear.infinity_trunk import load_vae
from wavear.token import check_clip_codes, encode_clip, scale_schedule
from wavear.grid import Grid, Scale
from wavear.resolution import register_169, scales_for

ROOT = "/gdata1/zhaojy/datasets/progvc720"
SPLIT = "/gdata1/zhaojy/exp/ProjectInfinity/progvc720_split.json"
register_169()
scales = scales_for("1M")
grid = Grid(scales=tuple(Scale(i, h, w) for i, (_, h, w) in enumerate(scales)), frames=33)

t0 = time.time()
if os.path.exists(SPLIT):
    split = load_split(SPLIT)
    print(f"[loader] split exists: {len(split['train'])} train / {len(split['val'])} val")
else:
    clips = list_clips(ROOT)
    split = freeze_split(clips, SPLIT, seed=0)
    print(f"[loader] froze split from {len(clips)} clips -> {SPLIT}")
split.setdefault("clip_frames", 81)

sampler = ClipSampler(split, "train", frames=33, seed=0)
clip, start = sampler.sample()
print(f"[loader] clip={os.path.basename(clip)} start={start}")

t = time.time()
frames = decode_clip(clip, 33, start)
print(f"[loader] decode: {tuple(frames.shape)} {frames.dtype} in {time.time()-t:.2f}s")

t = time.time()
images = frames_to_float(frames, "cuda")
vae = load_vae(json.load(open("/ghome/zhaojy/tasks/Infinity/wavear/pbs/model_args_vae_only.json"))["vae_path"])
print(f"[loader] vae loaded in {time.time()-t:.1f}s")

t = time.time()
sched = scale_schedule(grid)
with torch.no_grad():
    raws = []
    for i in range(images.shape[1]):
        raw = vae.encode_for_raw_features(images[:, i], scale_schedule=sched)[0]
        raws.append(raw.squeeze(2) if raw.dim() == 5 else raw)
    codes = encode_clip(vae.quantizer, torch.stack(raws, dim=1), sched)
dt = time.time() - t
check_clip_codes(codes, grid)
q0 = codes.q_by_cell[(0, 0)]
b0 = codes.bits_by_cell[(0, 0)]
qK = codes.q_by_cell[(grid.num_scales - 1, 0)]
print(f"[loader] encode 33f: {dt:.2f}s ({dt/33*1000:.0f} ms/frame)")
print(f"[loader] q[0]={tuple(q0.shape)} q[K-1]={tuple(qK.shape)} bits[0]={tuple(b0.shape)}")
print(f"[loader] bits range [{b0.min().item()}, {b0.max().item()}]")
print(f"[loader] gpu peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
print("[loader] PASS")
PY
