"""Reference cells for the temporal cross-attention adapter (PLAN §2.6).

A2 and BEN share the same mechanism and differ only in the *geometry* of the
adapter KV: A2 is a column (previous frame at the same / coarser scales), BEN
adds the past-finer diagonal plus the same-frame coarser cell.

This module returns an ordered tuple of :class:`Slot`, one per reference
cell.  The order is the slot order of PLAN §2.6 and is also the order in
which the model concatenates the KV tokens, so it must stay deterministic.

Guards (PLAN §2.6 "slot 边界"):

* ``k = 0`` has no coarser cell, ``k = K-1`` has no finer cell -> the slot is
  skipped, never padded with zero tokens.
* ``t = t_I + 1`` makes ``short`` and ``long`` the same frame -> the duplicate
  is dropped (the earlier slot wins, i.e. ``short`` keeps the role).
* no reference may be the target itself or a future frame.

The cell budget is the design parameter (owner decision 2026-12-06): slots
are counted in *cells*, and the realised KV token count is reported
separately by :func:`kv_tokens` because a fine cell is ~4000 tokens while a
coarse one is ~1.  A2 and BEN are therefore not token-matched, by design.
"""

from __future__ import annotations

from dataclasses import dataclass

from .grid import Cell, Grid
from .ip import IPPlan

ROLES = ("short", "long", "anchor", "spatial")
GEOMETRIES = ("a2", "ben")

#: ``(dk, dt, role)`` templates of PLAN §2.6, in slot order.
_COMMON_SLOTS: tuple[tuple[int, int, str], ...] = (
    (0, -1, "short"),    # 1: previous frame, same scale
    (-1, 0, "spatial"),  # 2: same frame, coarser
    (-1, -1, "short"),   # 3: previous frame, coarser
    (0, -2, "long"),     # 4: I frame, same scale (dt fixed up below)
    (-1, -2, "long"),    # 5: I frame, coarser (dt fixed up below)
)

#: Slots 6-8.  ``dk`` is relative to the target scale.
_TAIL_SLOTS: dict[str, tuple[tuple[int, int, str], ...]] = {    "a2": (
        (-2, -1, "short"),
        (-3, -1, "short"),
        (-4, -1, "short"),
    ),
    "ben": (
        (1, -1, "short"),
        (2, -1, "short"),
        (3, -1, "short"),
    ),
}

#: Indices (0-based) of the I-frame slots inside ``_COMMON_SLOTS``.
_I_FRAME_SLOT_INDICES: frozenset[int] = frozenset({3, 4})


@dataclass(frozen=True)
class Slot:
    """One reference cell of the adapter KV."""

    cell: Cell
    role: str
    dk: int  # k_ref - k_target (negative = coarser)
    dt: int  # t_target - t_ref   (positive = past)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}; use one of {ROLES}")
        if self.role == "spatial":
            if self.dt != 0 or self.dk >= 0:
                raise ValueError(
                    f"spatial slot must be the same frame, coarser scale; got {self}"
                )
        elif self.dt <= 0:
            raise ValueError(f"reference must be in the past, got dt={self.dt}")


def _i_slot_dt(plan: IPPlan, t: int) -> int:
    return t - plan.last_i(t)


def ref_slots(
    grid: Grid,
    plan: IPPlan,
    cell: Cell,
    geometry: str = "ben",
    i_role: str = "long",
) -> tuple[Slot, ...]:
    """Ordered reference cells for the adapter query at ``cell``.

    Args:
        grid: the cell grid (used for bounds checks).
        plan: the I/P plan (gives ``t_I`` and the reference frame indices).
        cell: ``(k, t)`` of the target cell; must be a P frame.
        geometry: ``"a2"`` (column) or ``"ben"`` (diagonal).
        i_role: role name of the I-frame slots.  PLAN §3 lists both ``long``
            and ``anchor`` for the I-frame reference; ``long`` is the default
            used by the dense stream, ``anchor`` is accepted for ablations.
    """
    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}; use one of {GEOMETRIES}")
    k, t = cell
    if not grid.contains(cell):
        raise ValueError(f"target cell {cell} is outside the grid")
    if plan.is_i(t):
        raise ValueError(f"cell {cell} is on an I frame; I frames have no adapter")

    t_i = plan.last_i(t)
    templates = list(_COMMON_SLOTS) + list(_TAIL_SLOTS[geometry])
    slots: list[Slot] = []
    seen: set[Cell] = set()

    for slot_index, (dk, dt, role) in enumerate(templates):
        if slot_index in _I_FRAME_SLOT_INDICES:  # slots 4-5: the I-frame pair
            dt = t_i - t
        ref = (k + dk, t + dt)
        if ref in seen:
            continue
        if not grid.contains(ref):
            continue
        if ref == cell:
            continue
        if role == "long" or role == "anchor":
            role = i_role
        slot = Slot(cell=ref, role=role, dk=ref[0] - k, dt=t - ref[1])
        slots.append(slot)
        seen.add(ref)

    assert_causal(tuple(slots), cell)
    return tuple(slots)


def a2_slots(grid: Grid, plan: IPPlan, cell: Cell, i_role: str = "long") -> tuple[Slot, ...]:
    return ref_slots(grid, plan, cell, geometry="a2", i_role=i_role)


def ben_slots(grid: Grid, plan: IPPlan, cell: Cell, i_role: str = "long") -> tuple[Slot, ...]:
    return ref_slots(grid, plan, cell, geometry="ben", i_role=i_role)


def kv_tokens(slots: tuple[Slot, ...], grid: Grid) -> int:
    """Realised KV token count of a slot list (report this next to bpp)."""
    return sum(grid.cell_tokens(slot.cell[0]) for slot in slots)


def kv_tokens_by_role(slots: tuple[Slot, ...], grid: Grid) -> dict[str, int]:
    out = {role: 0 for role in ROLES}
    for slot in slots:
        out[slot.role] += grid.cell_tokens(slot.cell[0])
    return out


def assert_causal(slots: tuple[Slot, ...], cell: Cell) -> None:
    """Every slot must be strictly in the past of ``cell``.

    Same-frame slots are allowed only when they are coarser (the ``spatial``
    role); nothing may read the target cell itself or a future frame.
    """
    for slot in slots:
        if slot.cell == cell:
            raise AssertionError(f"slot {slot} reads the target cell")
        if slot.cell[1] > cell[1]:
            raise AssertionError(f"slot {slot} is in the future of {cell}")
        if slot.cell[1] == cell[1] and slot.cell[0] >= cell[0]:
            raise AssertionError(f"slot {slot} is not coarser than {cell}")
