"""The 16:9 (1280x720) scale ladder — PLAN §2.9 (D3).

Infinity ships a fixed table of scale schedules keyed by ``h_div_w`` (h / w).
It has no 16:9 entry, so 720p would otherwise snap to ratio 1.75 -> latent
``48x84`` = 1344x768.  PLAN §2.9 fixes the codec at **1280x720**, i.e. latent
``45x80`` with a 16 VAE stride.

The table is registered **at runtime**, by mutating the imported dict in
place.  Nothing under ``infinity/`` is edited: ``precompute_rope2d_freqs_grid``
and ``Infinity.__init__`` read the same dict object, so registering before the
model is constructed gives us the 16:9 RoPE cache for free.

Two things to keep in mind:

* ``h_div_w_templates`` is a *numpy copy* made at import time, so a 720p clip
  does **not** appear there.  Pass ``h_div_w = H_DIV_W_169`` explicitly and/or
  use :func:`resolve_ratio`; do not rely on
  ``argmin(|h_div_w - h_div_w_templates|)`` (it would pick 0.5).
* Register once, before ``Infinity(...)``; the RoPE cache is built in the
  constructor.
"""

from __future__ import annotations

from typing import Iterable

H_DIV_W_169 = 0.5625  # 720 / 1280
HEIGHT_169 = 720
WIDTH_169 = 1280
VAE_STRIDE = 16
LATENT_HW_169 = (HEIGHT_169 // VAE_STRIDE, WIDTH_169 // VAE_STRIDE)  # (45, 80)

#: ``(h, w)`` latent grid per scale, coarse -> fine (PLAN §2.9).
LADDER_169: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 7),
    (6, 11),
    (8, 14),
    (12, 21),
    (16, 28),
    (20, 36),
    (24, 43),
    (32, 57),
    (40, 71),
    (45, 80),
)

#: Same pn prefixes as the stock table: 7 / 10 / 12 / 13 scales.
PN_SCALE_COUNTS: dict[str, int] = {
    "0.06M": 7,
    "0.25M": 10,
    "0.60M": 12,
    "1M": 13,
}


def _predefined_t() -> tuple[int, ...]:
    from infinity.utils.dynamic_resolution import predefined_t

    return tuple(predefined_t)


def ladder(num_scales: int = 13) -> tuple[tuple[int, int], ...]:
    """The first ``num_scales`` entries of the 16:9 ladder."""
    if not 1 <= num_scales <= len(LADDER_169):
        raise ValueError(
            f"num_scales must be in [1, {len(LADDER_169)}], got {num_scales}"
        )
    return LADDER_169[:num_scales]


def entry_169(pn: str = "1M") -> dict[str, object]:
    """Build one ``dynamic_resolution_h_w[0.5625][pn]`` entry."""
    if pn not in PN_SCALE_COUNTS:
        raise KeyError(f"unknown pn {pn!r}; use one of {tuple(PN_SCALE_COUNTS)}")
    hws = ladder(PN_SCALE_COUNTS[pn])
    ts = _predefined_t()[: len(hws)]
    h, w = hws[-1]
    return {
        "pixel": (h * VAE_STRIDE, w * VAE_STRIDE),
        "scales": [(t, hh, ww) for t, (hh, ww) in zip(ts, hws)],
    }


def register_169(pns: Iterable[str] | None = None) -> float:
    """Register the 16:9 ladder in ``dynamic_resolution_h_w`` (in place).

    Idempotent.  Call this **before** constructing ``Infinity`` so that the
    RoPE cache and the flex-attention block masks see the new ratio.
    """
    from infinity.utils import dynamic_resolution as dr

    pns = tuple(PN_SCALE_COUNTS) if pns is None else tuple(pns)
    bucket = dr.dynamic_resolution_h_w.setdefault(H_DIV_W_169, {})
    for pn in pns:
        bucket.setdefault(pn, entry_169(pn))

    # ``h_div_w_templates`` is a numpy copy made at import time; without it
    # ``compile_flex_attn`` maps 0.5625 to 0.5 via argmin and silently builds
    # block masks for the wrong ladder.  Patch every module that bound the name.
    import sys

    import numpy as np

    templates = dr.h_div_w_templates
    if not bool(np.isclose(templates, H_DIV_W_169).any()):
        templates = np.append(templates, H_DIV_W_169)
    dr.h_div_w_templates = templates
    for name in ("infinity.models.infinity", "infinity.utils.arg_util"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "h_div_w_templates"):
            module.h_div_w_templates = templates
    return H_DIV_W_169


def is_registered() -> bool:
    from infinity.utils import dynamic_resolution as dr

    entry = dr.dynamic_resolution_h_w.get(H_DIV_W_169)
    if not entry:
        return False
    return tuple(entry["1M"]["scales"]) == tuple(
        (t, h, w) for t, (h, w) in zip(_predefined_t(), LADDER_169)
    )


def resolve_ratio(h_div_w: float, tol: float = 1e-3) -> float:
    """Map a requested height/width to a schedule key, exact-ish first.

    Unlike ``argmin`` over ``h_div_w_templates`` this accepts the registered
    16:9 key and refuses to silently snap 0.5625 to 0.5.
    """
    from infinity.utils import dynamic_resolution as dr

    direct = round(h_div_w, 4)
    for key in dr.dynamic_resolution_h_w:
        if abs(key - h_div_w) <= tol:
            return key
    raise KeyError(
        f"no scale schedule for h_div_w={h_div_w} (rounded {direct}); "
        f"register it first (16:9 -> {H_DIV_W_169})"
    )


def scales_for(pn: str = "1M", h_div_w: float = H_DIV_W_169) -> tuple[tuple[int, int, int], ...]:
    """``(t, h, w)`` schedule as the model consumes it."""
    from infinity.utils import dynamic_resolution as dr

    register_169()
    key = resolve_ratio(h_div_w)
    return tuple(dr.dynamic_resolution_h_w[key][pn]["scales"])


def latent_hw(pn: str = "1M", h_div_w: float = H_DIV_W_169) -> tuple[int, int]:
    """Finest latent size ``(h, w)`` of the schedule."""
    _, h, w = scales_for(pn, h_div_w)[-1]
    return h, w
