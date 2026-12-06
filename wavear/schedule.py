"""Build :class:`~wavear.grid.Grid` objects from Infinity's resolution tables.

For the first video prototype we keep the **2-D per-frame VAE** and add the
temporal axis only in the AR.  Therefore every frame uses the same 2-D scale
schedule; the grid is simply ``scales x frames``.
"""

from __future__ import annotations

from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

from .grid import Grid, Scale


def available_pns() -> tuple[str, ...]:
    return tuple(dynamic_resolution_h_w[1.0].keys())


def available_ratios() -> tuple[float, ...]:
    return tuple(dynamic_resolution_h_w.keys())


def build_image_grid(
    pn: str = "0.06M",
    h_div_w: float = 1.0,
    frames: int = 1,
) -> Grid:
    """Build a grid from Infinity's ``pn`` / ``h_div_w`` / ``frames``.

    Args:
        pn: pixel budget, one of ``0.06M``, ``0.25M``, ``0.6M``, ``1M``.
        h_div_w: aspect-ratio template.  ``1.0`` is square.
        frames: number of frames.  ``1`` gives the image case; ``>1`` gives
            the per-frame 2-D VAE video case.
    """
    try:
        meta = dynamic_resolution_h_w[h_div_w][pn]
    except KeyError as exc:
        raise KeyError(
            f"unknown pn={pn!r} or h_div_w={h_div_w!r}; "
            f"pns={available_pns()}, ratios={available_ratios()}"
        ) from exc

    scales = tuple(
        Scale(index=i, height=h, width=w)
        for i, (_, h, w) in enumerate(meta["scales"])
    )
    return Grid(scales=scales, frames=frames)


def build_video_grid(
    pn: str = "0.06M",
    h_div_w: float = 1.0,
    frames: int = 33,
) -> Grid:
    """Alias for the per-frame 2-D VAE video grid."""
    return build_image_grid(pn=pn, h_div_w=h_div_w, frames=frames)
