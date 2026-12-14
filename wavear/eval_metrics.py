"""Metrics for one `wavear.eval` output dir: codec bpp, PSNR, LPIPS.

The recon came from `stream.war2` alone (decoder-only), so every PSNR/LPIPS
number here is a **codec** number, not a diagnostic.  GT is rebuilt through the
same pixel path the encoder used (`wavear.data.decode_yuv_clip`), so the
comparison is apples-to-apples (same fps resample + same resize).

CLI:

```bash
python -m wavear.eval_metrics --root <base dir with <run>/meta.json>
```
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

# The image ships an old `lpips` that looks for /opt/conda/weights.pt; the
# torch-free venv has the package *and* the pre-downloaded weights.  Do this at
# import time: by the time Lpips() runs, something may already have imported the
# image's copy, in which case a later sys.path insert cannot help.
_VENV_ROOT = None
for _site in glob.glob("/gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages"):
    if os.path.isdir(os.path.join(_site, "lpips", "weights")):
        sys.path.insert(0, _site)
        _bad = sys.modules.get("lpips")
        if _bad is not None and "/opt/conda" in str(getattr(_bad, "__file__", "")):
            del sys.modules["lpips"]
        # Import it NOW so that wavear.tok_metrics (imported later, inside
        # _PerceptualBundle) finds the venv copy in sys.modules instead of the
        # image's one, whose weights path does not exist.
        try:
            import lpips as _lpips_venv  # noqa: F401
        except Exception:  # pragma: no cover - reported when metrics run
            pass
        # DISTS_pytorch loads weights from ``sys.prefix/weights.pt``; with the
        # container's python that is /opt/conda/weights.pt (absent).  The venv
        # ships the file next to its own prefix -- link it in.
        _VENV_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_site)))
        break

import torch

from .data import decode_yuv_clip


class _PerceptualBundle:
    """LPIPS + t-LPIPS (+ DISTS when importable), reusing ``wavear.tok_metrics``."""

    def __init__(self, device: str = "cuda") -> None:
        from .tok_metrics import Dists, Perceptual

        self.perceptual = Perceptual(device=device)
        self.dists = None
        try:
            # DISTS_pytorch loads ``<sys.prefix>/weights.pt``; with the image's
            # python that is /opt/conda/weights.pt (absent).  The venv ships the
            # file at its own prefix, so point sys.prefix there just for the
            # construction and restore it immediately.
            _old_prefix = sys.prefix
            if _VENV_ROOT and os.path.isfile(os.path.join(_VENV_ROOT, "weights.pt")):
                sys.prefix = _VENV_ROOT
            try:
                self.dists = Dists(device=device)
            finally:
                sys.prefix = _old_prefix
        except Exception as exc:  # ImportError, or a missing weight file
            # Any DISTS failure must not take LPIPS down with it: the outer
            # handler would report "LPIPS unavailable" for a DISTS problem.
            print(f"[eval] DISTS unavailable: {type(exc).__name__}: {exc}")

    def lpips(self, recon, gt):
        return self.perceptual(recon, gt)

    def t_lpips(self, recon, gt):
        return self.perceptual.temporal(gt, recon)

    def dists_score(self, recon, gt):
        if self.dists is None:
            return None
        return self.dists(recon, gt)


def psnr_per_frame(recon: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """``(1,3,T,H,W)`` in [-1,1] -> ``(T,)`` dB (peak = 2.0 for the [-1,1] range)."""
    if recon.shape != gt.shape:
        raise ValueError(f"shape mismatch {tuple(recon.shape)} vs {tuple(gt.shape)}")
    mse = ((recon - gt) ** 2).mean(dim=(1, 3, 4))  # (B, T)
    return 10.0 * torch.log10(torch.tensor(4.0)) - 10.0 * torch.log10(mse.clamp_min(1e-12))


class Lpips:
    """``lpips`` package if importable; weights are pre-downloaded on the cluster."""

    def __init__(self, net: str = "alex", device: str = "cuda") -> None:
        # The image ships an old `lpips` (it looks for /opt/conda/weights.pt) and
        # the torch-free venv has the package plus the pre-downloaded weights.
        # PYTHONPATH alone did not win here, so put the venv in front explicitly.
        import glob
        import os
        import sys

        for site in glob.glob("/gdata1/zhaojy/envs/infinity/venv/lib/*/site-packages"):
            if os.path.isdir(os.path.join(site, "lpips", "weights")):
                sys.path.insert(0, site)
                break
        import lpips as lpips_pkg

        self.fn = lpips_pkg.LPIPS(net=net).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, recon: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = recon.shape
        r = recon.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).to(self.device)
        g = gt.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).to(self.device)
        return self.fn(r, g).reshape(b, t).mean(dim=0)  # (T,)


def load_gt(meta: dict) -> torch.Tensor:
    """Rebuild the exact GT frames the encoder saw -> ``(1,3,T,H,W)`` in [-1,1]."""
    frames = decode_yuv_clip(
        meta["clip"],
        meta["frames"],
        source_height=meta["source_size"][0],
        source_width=meta["source_size"][1],
        source_fps=meta["source_fps"],
        fps=meta["fps"],
        height=meta["height"],
        width=meta["width"],
    )
    # decode_yuv_clip returns (T,3,H,W) uint8 -> (1,3,T,H,W) in [-1,1]
    return (frames.float() / 127.5 - 1.0).permute(1, 0, 2, 3).unsqueeze(0)


def evaluate_dir(path: str, lpips: Lpips | None = None, device: str = "cuda") -> dict:
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    recon = torch.load(os.path.join(path, "recon.pt"), map_location=device)
    gt = load_gt(meta).to(device)
    psnr = psnr_per_frame(recon, gt)
    out = {
        "dir": path,
        "k_tx": meta["k_tx"],
        "i_period": meta["i_period"],
        "frames": meta["frames"],
        "height": meta["height"],
        "width": meta["width"],
        "nominal_bpp": meta["nominal_bpp"],
        "rate_bpp_ideal": meta["rate_bpp_ideal"],
        "bitstream_bytes": meta["bitstream_bytes"],
        "psnr": float(psnr.mean()),
        "psnr_min": float(psnr.min()),
    }
    if lpips is not None:
        if hasattr(lpips, "lpips"):
            out["lpips"] = float(lpips.lpips(recon, gt).mean())
            if recon.shape[2] > 1:
                out["t_lpips"] = float(lpips.t_lpips(recon, gt).mean())
                # r04 §9: "reuse the previous *decoded* frame" is a 0-bit
                # strategy, so it must appear as a row, not as a legend.  It is
                # also the honest floor of any copy mechanism: PSNR/LPIPS of
                # rec_{t-1} against gt_t.
                out["copy_prev_lpips"] = float(
                    lpips.lpips(recon[:, :, :-1], gt[:, :, 1:]).mean()
                )
                out["copy_prev_psnr"] = float(
                    psnr_per_frame(recon[:, :, :-1], gt[:, :, 1:]).mean()
                )
            dists = lpips.dists_score(recon, gt)
            if dists is not None:
                out["dists"] = float(dists.mean())
        else:  # plain callable (back-compat)
            out["lpips"] = float(lpips(recon, gt).mean())
    with open(os.path.join(path, "metrics_eval.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    return out


def main(argv=None) -> int:  # pragma: no cover - cluster only
    parser = argparse.ArgumentParser(description="bpp + PSNR/LPIPS for eval dirs")
    parser.add_argument("--root", required=True)
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    dirs = []
    for base, _subdirs, files in os.walk(args.root):
        if "meta.json" in files and "recon.pt" in files:
            dirs.append(base)
    if not dirs:
        raise FileNotFoundError(f"no eval dirs under {args.root}")
    dirs.sort()

    lpips = None
    if not args.no_lpips:
        try:
            lpips = _PerceptualBundle(device=args.device)
        except Exception as exc:  # weights / package missing
            print(f"[eval_metrics] LPIPS unavailable: {exc}")

    rows = [evaluate_dir(d, lpips, args.device) for d in dirs]
    head = (
        f"{'dir':<44} {'k_tx':>4} {'bpp_ideal':>9} {'bytes':>8} "
        f"{'lpips':>6} {'t-LPIPS':>7} {'DISTS':>6} {'psnr':>6}"
    )
    print(head)
    for row in rows:
        lp = f"{row['lpips']:.4f}" if "lpips" in row else "  n/a"
        tl = f"{row['t_lpips']:.4f}" if "t_lpips" in row else "   n/a"
        ds = f"{row['dists']:.4f}" if "dists" in row else "  n/a"
        print(
            f"{os.path.basename(row['dir']):<44} {row['k_tx']:>4} "
            f"{row['rate_bpp_ideal']:>9.5f} {row['bitstream_bytes']:>8} "
            f"{lp:>6} {tl:>7} {ds:>6} {row['psnr']:>6.2f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
