"""CPU smoke test / demo for the wavear grid layer.

Usage:
    python -m wavear.smoke
    python -m wavear.smoke --order grouped --context ben --frames 5 --dense
"""

from __future__ import annotations

import argparse

import torch

from .config import WaveARConfig
from .mask import token_mask
from .state_builder import build_cell_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pn", default="0.06M")
    parser.add_argument("--h-div-w", type=float, default=1.0)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument(
        "--order",
        default="wavefront",
        choices=["frame_major", "scale_major", "wavefront", "grouped"],
    )
    parser.add_argument("--tie", default="k", choices=["k", "t"])
    parser.add_argument("--context", default="ben", choices=["causal", "wavefront", "ben"])
    parser.add_argument("--state", default="prefix", choices=["prefix", "context"])
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--coarse-scales", type=int, default=2)
    parser.add_argument("--code-dim", type=int, default=32)
    parser.add_argument("--dense", action="store_true", help="also build a dense token mask")
    args = parser.parse_args()

    cfg = WaveARConfig(
        pn=args.pn,
        h_div_w=args.h_div_w,
        frames=args.frames,
        order=args.order,
        tie=args.tie,
        group_size=args.group_size,
        coarse_scales=args.coarse_scales,
        context=args.context,
        state=args.state,
    )
    plan = cfg.build_plan()
    print("summary:", plan.summary())
    print("grid   :", plan.grid)
    print("order  : first", plan.order[:8], "... last", plan.order[-4:])

    target = plan.order[len(plan.order) // 2]
    state_cells = plan.states[target]
    print(f"target : {target}, state cells = {len(state_cells)}")
    print(f"         {sorted(state_cells)}")

    q_by_cell = {
        cell: torch.randn(
            1,
            args.code_dim,
            plan.grid.scale(cell[0]).height,
            plan.grid.scale(cell[0]).width,
        )
        for cell in plan.grid.all_cells()
    }
    state = build_cell_state(q_by_cell, plan.grid, target, state_cells)
    print("state  :", None if state is None else tuple(state.shape))

    if args.dense:
        mask = token_mask(plan.layout, plan.adjacency)
        print("dense  :", tuple(mask.shape), "nnz =", int(mask.sum()))


if __name__ == "__main__":
    main()
