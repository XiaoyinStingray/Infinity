"""Glue between ``wavear`` and the frozen Infinity-2B checkpoint.

**Not yet verified on the real model.**  Locally we have no ``flash_attn``, no
weights and torch 2.3 without ``flex_attention``; this file is written to be
debugged on G121 (3090, sm86) in small steps, which is why every stage prints
shapes and every assumption is an assertion:

```text
1  register_169()                 -> the 16:9 schedule exists
2  TemporalInfinity.self_check()  -> norm0_ve is Identity, rope key hit,
                                     tokens_per_frame, block count
3  forward_window(one I frame)    -> bit-identical to the stock image path
4  forward_window(I + P)          -> finite logits, gamma/beta still 0
```

Nothing here edits ``infinity/``: the 16:9 ladder is registered at runtime, the
adapter rides a forward hook on ``block.sa``, and the RoPE cache is a plain
dict entry (``rope2d_freqs_grid``) that the pretrained attention already looks
up by the schedule key.

What the caller must provide
----------------------------
* an **already constructed** ``Infinity`` with ``use_flex_attn=1``,
  ``video_frames=1``, ``rope2d_each_sa_layer=1``, ``rope2d_normalized_by_hw=2``,
  ``train_h_div_w_list=[0.5625]``, ``batch_size=B``;
* its ``vae`` (only ``quantizer`` is used, see ``wavear/token.py``).

Ownership: the pretrained model stays frozen except for whatever the training
script decides to unfreeze; this module only owns the new parameters
(``DenseTemporal`` gates, ``RefRoles``, ``TemporalAdapter``, ``E_time``,
``E_type``, ``E_start``).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import torch
import torch.nn as nn

from .grid import Cell, Grid
from .ip import IPPlan
from .layout import VideoLayout, tile_rope_cache
from .lora import build_lora, lora_enabled
from .model import AdapterStep, CellInput, assemble_input, run_blocks
from .prior import FlipCorrection, ResAdapter
from .slots import ref_slots
from .temporal import DenseTemporal, RefRoles, TemporalAdapter
from .token import ClipCodes, codesum_at, ref_frame_cells, same_frame_cells


# ----------------------------------------------------------------------
# the mask that makes the pretrained attention frame-local
# ----------------------------------------------------------------------
class TemporalAttn(nn.Module):
    """Drop-in for ``Infinity``'s compiled ``attn_fn``.

    Same call contract as ``infinity.models.flex_attn.FlexAttn``:
    ``q, k, v`` are ``(B, H, L, head_dim)`` and the output is ``(B, H, L, hd)``.
    The block mask comes from ``wavear.mask.token_mask_mod`` (frame-local +
    scale-causal), so the pretrained attention never reads another frame.
    """

    def __init__(self, mask_mod, batch: int, heads: int, length: int, device="cuda") -> None:
        super().__init__()
        import os

        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        # The uncompiled path materialises dense scores in BOTH directions
        # (H*L^2), which is what OOMed at 720p.  Compiled flex uses the block
        # mask, and the mask only covers ~1/13 of the grid (scale-causal).
        # One shape per pn, so the compile cost is paid once.
        use_compile = os.environ.get("WAVEAR_FLEX_COMPILE", "1") == "1"
        self.flex_attention = torch.compile(flex_attention) if use_compile else flex_attention
        self.block_mask = create_block_mask(
            mask_mod,
            B=batch,
            H=heads,
            Q_LEN=length,
            KV_LEN=length,
            device=device,
            _compile=use_compile,
        )

    def forward(self, q, k, v, scale=None):  # noqa: ANN001
        out = self.flex_attention(
            q.to(v.dtype), k.to(v.dtype), v, block_mask=self.block_mask, scale=scale
        )
        return out


# ----------------------------------------------------------------------
# text path (mirrors Infinity.forward §1.1)
# ----------------------------------------------------------------------
@dataclass
class TextCtx:
    sos: torch.Tensor  # (B, 1, C) text sos + pos_start
    cond_BD: torch.Tensor  # (B, C) raw, for get_logits
    cond_BD_or_gss: torch.Tensor  # (B, 6C) for the blocks
    ca_kv: tuple


def prepare_text(model, label_B_or_BLT, *, drop_cond: bool = False) -> TextCtx:
    """Run the frozen T5/AdaLN front-end once, exactly like ``Infinity.forward``.

    ``label_B_or_BLT`` is ``(kv_compact, lens, cu_seqlens_k, max_seqlen_k)``.
    With the null prompt, ``kv_compact`` is ``model.cfg_uncond`` expanded.
    """
    if getattr(model, "cond_drop_rate", 0.0) != 0.0:
        raise AssertionError(
            "cond_drop_rate must be 0 for compression (PLAN §3.1); "
            f"got {model.cond_drop_rate}"
        )
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
    # kv_compact is (sum(lens), Ct5); the batch is the number of sequences
    batch = len(lens)
    with torch.amp.autocast("cuda", enabled=False):
        if drop_cond:
            total = 0
            for le in lens:
                kv_compact[total : total + le] = model.cfg_uncond[:le]
                total += le
        kv_compact = model.text_norm(kv_compact).contiguous()
        sos = cond_BD = model.text_proj_for_sos(
            (kv_compact, cu_seqlens_k, max_seqlen_k)
        ).float().contiguous()
        kv_compact = model.text_proj_for_ca(kv_compact).contiguous()
        ca_kv = (kv_compact, cu_seqlens_k, max_seqlen_k)
        cond_BD_or_gss = model.shared_ada_lin(cond_BD).contiguous()
        sos = sos.unsqueeze(1).expand(batch, 1, -1) + model.pos_start.expand(batch, 1, -1)
        import os as _os

        if _os.environ.get("WAVEAR_DEBUG"):
            print(
                f"[prepare_text] kv={tuple(kv_compact.shape)} lens={lens} "
                f"cu={tuple(cu_seqlens_k.shape)} max={max_seqlen_k} "
                f"cond={tuple(cond_BD.shape)} sos={tuple(sos.shape)} batch={batch}"
            )
    return TextCtx(sos=sos, cond_BD=cond_BD, cond_BD_or_gss=cond_BD_or_gss, ca_kv=ca_kv)


def null_label(model, batch: int):
    """``(kv_compact, lens, cu_seqlens_k, max_seqlen_k)`` for the null prompt."""
    total = getattr(model, "text_maxlen", None)
    if total is None:
        raise AttributeError("model.text_maxlen is required for the null prompt")
    # ca_kv wants (sum(lens), Ct5), not (B, L, C): basic.py:403 does
    # F.linear(kv_compact).view(N, 2, H, head_dim) with N = kv_compact.shape[0].
    kv = (
        model.cfg_uncond[:total]
        .unsqueeze(0)
        .expand(batch, -1, -1)
        .contiguous()
        .reshape(batch * total, -1)
    )
    lens = [total] * batch
    cu = torch.arange(0, batch * total + 1, total, dtype=torch.int32, device=kv.device)
    return kv, lens, cu, total


# ----------------------------------------------------------------------
# per-frame 2D RoPE for the adapter
# ----------------------------------------------------------------------
class FrameRope:
    """Apply the checkpoint's 2D RoPE to adapter q / k, per cell.

    The pretrained cache is single-image: ``(2, 1, 1, 1, tokens_per_frame,
    head_dim/2)`` with cell ``k`` occupying ``[prefix_k, prefix_k + N_k)``.
    Every cell -- query or reference, at any scale -- therefore gets *its own*
    spatial positions, which is what PLAN §2.4 asks for ("给参考和目标一个空间
    对应").  Without this the adapter is content-only.
    """

    def __init__(self, cache: torch.Tensor, grid: Grid) -> None:
        if cache.ndim != 6:
            raise ValueError(f"unexpected rope cache shape {tuple(cache.shape)}")
        self.cache = cache
        self.grid = grid
        self._prefix = [
            sum(grid.cell_tokens(kk) for kk in range(k)) for k in range(grid.num_scales)
        ]

    def positions(self, k: int) -> torch.Tensor:
        start = self._prefix[k]
        stop = start + self.grid.cell_tokens(k)
        return self.cache[:, :, :, :, start:stop]

    @staticmethod
    def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        if x.shape[2] != rope.shape[4]:
            raise ValueError(
                f"rope has {rope.shape[4]} positions, tensor has {x.shape[2]} tokens"
            )
        cos = rope[0].reshape(rope.shape[4], -1).to(device=x.device, dtype=x.dtype)
        sin = rope[1].reshape(rope.shape[4], -1).to(device=x.device, dtype=x.dtype)
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        first, second = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack([cos * first - sin * second, sin * first + cos * second], dim=-1)
        return rotated.flatten(-2)

    def __call__(self, q, k, q_cell, kv_cells):  # noqa: ANN001
        q = self._rotate(q, self.positions(q_cell[0]))
        parts = []
        offset = 0
        for cell in kv_cells:
            count = self.grid.cell_tokens(cell[0])
            parts.append(self._rotate(k[:, :, offset : offset + count], self.positions(cell[0])))
            offset += count
        if offset != k.shape[2]:
            raise ValueError(f"kv has {k.shape[2]} tokens, slots cover {offset}")
        return q, torch.cat(parts, dim=2)


def build_input_adapter(dim: int, hidden: int | None = None) -> nn.Sequential:
    """P-only MLP between the token embedding and block 0 (PLAN_r03 §2.2).

    ``x <- x + MLP(x)`` with a zero-initialised last layer, so at step 0 the P
    frame is still bit-identical to the frozen model.
    """
    hidden = hidden or max(dim // 4, 1)
    mlp = nn.Sequential(
        nn.Linear(dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, dim),
    )
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp


# ----------------------------------------------------------------------
# the temporal wrapper
# ----------------------------------------------------------------------
class TemporalInfinity(nn.Module):
    """Owns the new parameters and the outer loop; the trunk stays frozen."""

    def __init__(
        self,
        model,
        *,
        grid: Grid,
        plan: IPPlan,
        geometry: str = "ben",
        adapter_layers: tuple[int, ...] | None = None,
        adapter_every: int = 4,
        checkpoint_blocks: bool = False,
        checkpoint_frames: bool = False,
        per_frame: bool = False,
        lora_rank: int = 0,
        lora_alpha: int = 32,
        lora_layers: tuple[int, ...] | None = None,
        input_adapter: bool = False,
        input_adapter_hidden: int | None = None,
        p_head: bool = False,
        residual_input: bool = False,
        residual_bits: bool = False,
        per_token_gate: bool = False,
        ref_jitter: float = 0.0,
        resid_hidden: int | None = None,
        resid_streams: int = 3,
    ) -> None:
        super().__init__()
        self.model = model
        self.grid = grid
        self.plan = plan
        self.geometry = geometry
        dim = int(model.C)
        heads = int(model.num_heads)

        self.dense = DenseTemporal(
            num_scales=grid.num_scales, dim=dim, nm0=not isinstance(model.norm0_ve, nn.Identity)
        )
        self.roles = RefRoles(dim)
        self.dense.roles = self.roles  # one shared E_role table (PLAN §3)

        depth = len(model.unregistered_blocks)
        if adapter_layers is None:
            adapter_layers = tuple(range(adapter_every - 1, depth, adapter_every))
        if not adapter_layers:
            raise ValueError("at least one adapter layer is required")
        self.bf16 = bool(getattr(model, "_wavear_bf16", False))
        self.checkpoint_blocks = checkpoint_blocks
        # Frame-level checkpointing keeps only each frame's input (~90 MB) instead
        # of all 32 block inputs (~2.9 GB/frame).  With W=8 that is 23 GB -> 0.7 GB;
        # the backward recomputes one frame at a time.
        self.checkpoint_frames = checkpoint_frames
        self._block_index = {id(b): i for i, b in enumerate(model.unregistered_blocks)}
        #: run a window frame by frame (720p needs it: a fused 87k-token
        #: sequence makes uncompiled flex_attention materialise its scores)
        self.per_frame = per_frame
        self.adapter_layers = tuple(sorted(adapter_layers))
        # Δt tables are a property of the GOP, not of the clip length: a 17-frame
        # eval clip on a ckpt trained with a 33-frame GOP must have the same
        # e_time / b_dt shapes (otherwise the milestone cannot be loaded).
        max_dt = max(plan.resolved_i_period - 1, 1)
        self.adapters = nn.ModuleDict(
            {
                str(layer): TemporalAdapter(
                    dim=dim, num_heads=heads, roles=self.roles, max_dt=max_dt,
                    per_token_gate=per_token_gate,
                )
                for layer in self.adapter_layers
            }
        )
        # adapter keyed by str for ModuleDict; the hooks want int keys
        self._adapter_by_layer = {int(k): v for k, v in self.adapters.items()}

        self.e_time = nn.Embedding(max_dt, dim)
        self.e_type = nn.Parameter(torch.zeros(1, 1, dim))
        self.e_start = nn.Parameter(torch.zeros(1, 1, dim))
        for param in (self.e_type, self.e_start):
            nn.init.zeros_(param.data)
        nn.init.zeros_(self.e_time.weight.data)
        self.max_dt = max_dt

        # ---- r03 tokenizer-interface modules (PLAN_r03 §2.2-§2.4) ----------
        # All three are P-only: an I frame must stay bit-identical to the frozen
        # image codec, so they are switched off per forward (not just untrained).
        if input_adapter:
            self.input_adapter = build_input_adapter(dim, input_adapter_hidden)
        else:
            self.input_adapter = None
        if p_head:
            base_head = getattr(model, "head", None)
            if base_head is None:
                raise AttributeError("model exposes no .head to copy for the P head")
            self.p_head = copy.deepcopy(base_head)
            self.p_head.requires_grad_(True)
        else:
            self.p_head = None
        if lora_rank:
            self.lora = build_lora(
                model.unregistered_blocks,
                rank=lora_rank,
                alpha=lora_alpha,
                layers=lora_layers,
            )
        else:
            self.lora = nn.ModuleDict()

        # ---- r04 differential reference (PLAN_r04 §3.1) ---------------------
        # M1 only: r05 deleted the logits-side prior, because the P-frame target
        # itself became a residual bit (PLAN_r05 §2).
        # r05 needs the previous *code* for the p(d) relabel even without M1, so
        # building the reference streams is driven by either flag.
        self.wants_refs = bool(residual_input or residual_bits)
        #: how many reference streams M1 consumes.  3 = [ref_s, ref_l, corr],
        #: 2 = [ref_s, corr], 1 = [ref_s].  The concat is the memory cost
        #: (~590 MB per stream at W=8 / 720p / bf16) and r03 already peaked at
        #: 79.15 GiB reserved, so this is the first knob to turn if Gate 1 OOMs.
        self.resid_streams = max(1, min(3, int(resid_streams)))
        if residual_input:
            self.resid_adapter = ResAdapter(dim, resid_hidden, streams=self.resid_streams)
        else:
            self.resid_adapter = None
        # r05: no logits-side prior at all.  The only extra parameter is a
        # per-scale *output bias* -- the static entropy table a real codec always
        # has: logit1 += c/2, logit0 -= c/2 with c = logit(p_flip) from the train
        # split.  Not a gate: no content dependence, no threshold, trainable.
        # c = 0 (the default) is a bit-identical no-op (I1).
        self.residual_bits = bool(residual_bits)
        if residual_bits:
            self.p_bias = nn.Parameter(torch.zeros(grid.num_scales, int(model.d_vae)))
            # r05 g_phi: the only path with a *direct* gradient to "does this bit
            # flip"; the swap alone leaves the head learning p(b) again.
            self.flip_correction = FlipCorrection(dim) if residual_bits else None
        else:
            self.p_bias = None
            self.flip_correction = None
        #: r04 §3.5: flip reference bits so "the reference may be wrong" is trained
        self.ref_jitter = float(ref_jitter)
        #: r04 monitoring: ||corr|| / ||ref_s|| (one sync per forward, not per cell)
        self.last_ref_stats: dict[str, float] = {}

        self._rope_keys: dict[str, torch.Tensor] = {}
        self._per_frame_rope: torch.Tensor | None = None
        self._attn_cache: dict[tuple[int, int], "TemporalAttn"] = {}

    # ------------------------------------------------------------------
    # small pieces
    # ------------------------------------------------------------------
    def p_frame_for(self, layout: VideoLayout) -> bool:
        """True for an all-P layout, False for an all-I layout.

        Mixed layouts are rejected: the P-only modules are toggled per forward
        and ``torch.utils.checkpoint`` re-runs the blocks during backward, so a
        single forward must have a single frame type.
        """
        flags = [self.plan.is_i(t) for t in layout.frames]
        if all(flags):
            return False
        if any(flags):
            raise ValueError(
                f"mixed I/P layout {layout.frames}: run with per_frame=True so each "
                "forward carries one frame type (P-only LoRA/input adapter)"
            )
        return True

    def _logits(self, h: torch.Tensor, cond, p_frame: bool) -> torch.Tensor:
        """P frames may use the trainable head copy; I frames never do."""
        if p_frame and self.p_head is not None:
            with torch.amp.autocast("cuda", enabled=False):
                return self.p_head(self.model.head_nm(h.float(), cond.float()))
        return self.model.get_logits(h, cond)

    def autocast(self):
        """The blocks are bf16 when loaded with bf16=True; the stock forward and
        our own loop must run under the same autocast or F.linear dtype-mismatches."""
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """``word_embed(norm0_ve(x))`` on ``(B, d, h, w)`` -> ``(B, N, C)``.

        ``nn.Linear`` / ``nn.LayerNorm`` act on the **last** dim, so the
        channel axis must be moved there first; passing ``(B, d, h, w)``
        straight in would normalise / project over ``w``.
        """
        if x.ndim == 4:
            x = x.permute(0, 2, 3, 1)  # (B, d, h, w) -> (B, h, w, d)
            out = self.model.word_embed(self.model.norm0_ve(x))
            return out.flatten(1, 2)  # (B, h*w, C)
        out = self.model.word_embed(self.model.norm0_ve(x))
        return out.flatten(2).transpose(1, 2)

    def lvl_extra(self, k: int, t: int, batch: int, dtype, device) -> torch.Tensor:
        """``lvl_embed[k]`` (+ ``E_start`` at k=0, ``E_time``/``E_type``) on a P frame."""
        extra = self.model.lvl_embed.weight[k].to(dtype=dtype, device=device)
        extra = extra.view(1, 1, -1).expand(batch, 1, -1)
        if not self.plan.is_i(t):
            extra = extra + self.e_type.to(dtype=dtype)
            extra = extra + self.e_time.weight[self.plan.time_index(t)].to(dtype=dtype).view(1, 1, -1)
            if k == 0:
                # PLAN §2.3: the P-frame SOS gets E_start (zero-init) on top
                extra = extra + self.e_start.to(dtype=dtype)
        return extra

    def schedule_key(self, layout: VideoLayout) -> tuple[tuple[int, int, int], ...]:
        """Flat per-token schedule of the window (``t`` forced to 1)."""
        return tuple(
            (1, self.grid.scale(k).height, self.grid.scale(k).width)
            for _ in layout.frames
            for k in range(self.grid.num_scales)
        )

    def register_rope(self, layout: VideoLayout) -> tuple[tuple[int, int, int], ...]:
        """Register the per-frame-tiled RoPE cache under this layout's key."""
        key = self.schedule_key(layout)
        if str(key) in self._rope_keys:
            return key
        per_frame_key = str(
            tuple((1, self.grid.scale(k).height, self.grid.scale(k).width)
                  for k in range(self.grid.num_scales))
        )
        cache = self.model.rope2d_freqs_grid.get(per_frame_key)
        if cache is None:
            raise KeyError(
                f"no RoPE cache for {per_frame_key}; call register_169() before "
                "constructing Infinity (the cache is built in __init__)"
            )
        tiled = tile_rope_cache(cache, len(layout.frames), layout.tokens_per_frame)
        self.model.rope2d_freqs_grid[str(key)] = tiled
        self._rope_keys[str(key)] = tiled
        self._per_frame_rope = cache
        return key

    def frame_rope(self) -> "FrameRope | None":
        if self._per_frame_rope is None:
            return None
        return FrameRope(self._per_frame_rope, self.grid)

    def build_attn(self, layout: VideoLayout, batch: int):
        """Block-causal attention for this exact layout (no dense mask).

        The layout is frame-major, scale-major, so a scale block's allowed KV is
        its contiguous prefix -- see ``wavear/attn.py``.
        """
        from .attn import BlockCausalAttn
        from .context import assert_frame_local, same_frame_context
        from .mask import TokenLayout, cell_adjacency

        order = tuple(layout.ranges)  # window cells, in layout order
        layout_for_mask = TokenLayout.from_layout(layout)
        adjacency = cell_adjacency(self.grid, order, same_frame_context)
        assert_frame_local(adjacency, order)  # runtime guard, not only in tests
        length = layout_for_mask.num_tokens
        if len(layout.frames) != 1:
            raise ValueError(
                "prefix-based block-causal attention is per frame; a fused "
                f"multi-frame layout {layout.frames} would leak across frames. "
                "Run with --per-frame."
            )
        block_sizes = tuple(self.grid.cell_tokens(k) for k in range(self.grid.num_scales))
        if length != sum(block_sizes):
            raise AssertionError(f"layout has {length} tokens, blocks sum to {sum(block_sizes)}")
        return BlockCausalAttn(block_sizes)
    # ------------------------------------------------------------------
    # inputs
    # ------------------------------------------------------------------
    def make_ref_flip(self, q: dict[Cell, torch.Tensor]) -> dict[Cell, torch.Tensor]:
        """r05 §4.3: the single jitter sample, shared by the input *and* the target.

        Returns ``{cell: bool mask}`` with ``True`` = this channel (bit) is
        flipped.  The same mask is applied to codes for ``ref_s/ref_l/corr`` and
        to bits for ``d = b XOR r``, which is what keeps the training target and
        the decoder's ``b_prev`` the same tensor semantics (I6).
        """
        if self.ref_jitter <= 0:
            return {}
        return {
            cell: torch.rand(value.shape, device=value.device) < self.ref_jitter
            for cell, value in q.items()
        }

    @staticmethod
    def _apply_flip(
        q: dict[Cell, torch.Tensor], flip: dict[Cell, torch.Tensor] | None
    ) -> dict[Cell, torch.Tensor]:
        if not flip:
            return q
        out: dict[Cell, torch.Tensor] = {}
        for cell, value in q.items():
            mask = flip.get(cell)
            out[cell] = value if mask is None else torch.where(mask, -value, value)
        return out

    @staticmethod
    def prev_bits(bits_by_cell: dict[Cell, torch.Tensor], cell: Cell) -> torch.Tensor:
        """r05: ``b_prev`` for ``cell = (k, t)`` is ``bits[(k, t-1)]``.

        Never falls back to zeros: a missing previous cell means the caller broke
        the clip invariant, and a silent zero would corrupt every ``d`` (G2).
        """
        key = (cell[0], cell[1] - 1)
        if key not in bits_by_cell:
            raise KeyError(f"no b_prev for {cell}: {key} is not in bits_by_cell")
        return bits_by_cell[key]

    def cell_inputs(
        self,
        codes: ClipCodes,
        layout: VideoLayout,
        batch: int,
        dtype,
        device,
        *,
        ref_flip: dict[Cell, torch.Tensor] | None = None,
    ) -> dict[Cell, CellInput]:
        q = codes.q_by_cell
        # r04 §3.5: a reference is the *decoder's own* previous output at
        # inference and GT at train time.  Flipping a reference bit = negating
        # that channel of q (BSQ: bit <-> sign), so no quantizer is needed here.
        # Only reference frames are jittered; a cell's own frame is either
        # transmitted (exact) or being predicted (must not be perturbed).
        q_jit = self._apply_flip(q, ref_flip)
        inputs: dict[Cell, CellInput] = {}
        for t in layout.frames:
            frame_q = (
                {cell: (q[cell] if cell[1] == t else q_jit[cell]) for cell in q}
                if q_jit is not q
                else q
            )
            for k in range(self.grid.num_scales):
                cell = (k, t)
                same = codesum_at(
                    frame_q, self.grid, cell, same_frame_cells(self.grid, cell)
                )
                short = long = None
                ref_s = ref_l = corr = None
                if not self.plan.is_i(t):
                    t_short = self.plan.short_ref(t)
                    t_long = self.plan.long_ref(t)
                    if t_short is not None:
                        short = codesum_at(
                            frame_q, self.grid, cell,
                            ref_frame_cells(self.grid, k, t_short),
                        )
                    if t_long is not None and t_long != t_short:
                        # t = t_I + 1: short and long are the same frame (I8)
                        long = codesum_at(
                            frame_q, self.grid, cell,
                            ref_frame_cells(self.grid, k, t_long),
                        )
                    if self.wants_refs and t_short is not None:
                        # native cell of the same scale: no resampling (PLAN_r04 C1)
                        ref_s = frame_q.get((k, t_short))
                        if t_long is not None and t_long != t_short:
                            ref_l = frame_q.get((k, t_long))
                        # r05 §4.4: corr uses only the *transmitted* scales,
                        # k' < min(k, k_tx).  For a tx cell that is its own
                        # decoded prefix (k' < k); for a suffix cell it is the
                        # whole tx prefix, so the generated coarser cells never
                        # feed back into corr (otherwise corr -> 0 by self-copy)
                        # and the decoder can compute the same value when it gets
                        # there (no zero placeholders leak into the sum).
                        k_corr = min(k, self.plan.k_tx)
                        if k_corr > 0:
                            coarse = codesum_at(
                                frame_q, self.grid, cell,
                                ref_frame_cells(self.grid, k_corr - 1, t_short),
                            )
                            current = (
                                same
                                if k_corr == k
                                else codesum_at(
                                    frame_q, self.grid, cell,
                                    tuple((kk, t) for kk in range(k_corr)),
                                )
                            )
                            if coarse is not None and current is not None:
                                corr = coarse - current
                inputs[cell] = CellInput(
                    same=same,
                    short=short,
                    long=long,
                    extra=self.lvl_extra(k, t, batch, dtype, device),
                    ref_s=ref_s,
                    ref_l=ref_l,
                    corr=corr,
                )
        if self.wants_refs:
            self._record_ref_stats(inputs)
        return inputs

    def _record_ref_stats(self, inputs: dict[Cell, CellInput]) -> None:
        """``mean|corr| / mean|ref_s|`` per window: how much the coarse layers moved.

        One ``float()`` at the end, not one per cell: this runs inside the
        training step and a hundred GPU syncs would be worse than the metric.
        """
        nums = [item.corr.detach().abs().mean() for item in inputs.values() if item.corr is not None]
        dens = [item.ref_s.detach().abs().mean() for item in inputs.values() if item.ref_s is not None]
        if not nums or not dens:
            self.last_ref_stats = {}
            return
        den = torch.stack(dens).mean().clamp_min(1e-6)
        self.last_ref_stats = {
            "corr_over_ref": float(torch.stack(nums).mean() / den),
        }




    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def _layer_of(self, block):
        index = self._block_index.get(id(block))
        if index is None:
            raise KeyError("block is not part of this trunk")
        return index

    @torch.no_grad()
    def needed_prefix_cells(self, first_t: int) -> set[Cell]:
        """Cells of a *prefix* frame that the window's first frame actually reads.

        The adapter's KV budget is 6-10 cells per query cell, so only a handful of
        prefix cells are ever referenced (plus the I frame).  Caching every cell of
        every prefix frame cost ~17 GiB at 16 adapter layers and OOM'd Gate-1.
        """
        out: set[Cell] = set()
        for k in range(self.grid.num_scales):
            for slot in ref_slots(self.grid, self.plan, (k, first_t), geometry=self.geometry):
                out.add(slot.cell)
        return out

    def build_prefix_cache(self, codes: ClipCodes, text: TextCtx, frames) -> dict:
        """Run the frames before the window and cache their layer-l hidden.

        D2: the I frame and the P frames ahead of the window feed the adapter
        K/V of the window, detached.  Each prefix frame is a one-frame window
        with the growing cache, so the cached values are exactly what the fused
        forward would see (pre-adapter hidden, see walkthrough in model.py).
        """
        cache: dict = {}
        # The prefix KV is detached by construction (D2: "只来自 cache，detach"), so
        # building a graph for it is pure waste: at W=8 with a 25-frame prefix it is
        # a second full window per step, and it also made the I frame run under grad
        # (which the P-only guard rejects).  No grad, no graph, same numbers.
        with torch.no_grad():
            for t in tuple(frames):
                layout = VideoLayout.build(self.grid, self.plan, (t,))
                dtype = codes.q_by_cell[(0, t)].dtype
                batch = codes.q_by_cell[(0, t)].shape[0]
                prefix_inputs = self.cell_inputs(
                    codes, layout, batch, dtype, "cuda"
                )
                x = assemble_input(
                    layout, self.dense, prefix_inputs, embed=self.embed, sos=text.sos
                )
                # cell_inputs must reach forward_from_x, or the cached adapter
                # K/V are produced by a network *without* M1/M2 while the window
                # frames (and inference) use them -- two different models feeding
                # the same adapter.  For the I frame both are inert (ref_s=None).
                self.forward_from_x(
                    x, layout, text, cache=cache, cell_inputs=prefix_inputs
                )
        return cache

    def forward_window(
        self,
        codes: ClipCodes,
        text: TextCtx,
        *,
        frames: tuple[int, ...] | None = None,
        cache: dict | None = None,
        prefix: tuple[int, ...] | None = None,
        per_frame: bool | None = None,
        ref_flip: dict[Cell, torch.Tensor] | None = None,
    ):
        """Run one window (training) in a single sequence.

        Returns ``(logits, hidden, layout)``; ``layout`` is the only legal way
        to slice cells out of ``logits`` / ``hidden``.
        """
        layout = VideoLayout.build(self.grid, self.plan, frames)
        if cache is None and prefix:
            cache = self.build_prefix_cache(codes, text, prefix)
            # keep only the cells this window can read (the I frame + the handful
            # of KV cells); everything else is ~15 GiB of dead tensors
            keep = self.needed_prefix_cells(layout.frames[0])
            for bucket in cache.values():
                for cell in [c for c in bucket if c not in keep]:
                    del bucket[cell]
        if per_frame is None:
            per_frame = self.per_frame
        if per_frame:
            return self._forward_per_frame(codes, text, layout, cache, ref_flip=ref_flip)
        batch = next(iter(codes.q_by_cell.values())).shape[0]
        dtype = next(iter(codes.q_by_cell.values())).dtype
        inputs = self.cell_inputs(
            codes, layout, batch, dtype, "cuda", ref_flip=ref_flip
        )
        x = assemble_input(
            layout, self.dense, inputs, embed=self.embed, sos=text.sos
        )
        return self.forward_from_x(x, layout, text, cache=cache, cell_inputs=inputs)

    def forward_from_x(
        self,
        x: torch.Tensor,
        layout: VideoLayout,
        text: TextCtx,
        *,
        cache: dict | None = None,
        capture_detach: bool = True,
        capture: bool = True,
        p_frame: bool | None = None,
        checkpoint_blocks: bool | None = None,
        capture_cells=None,
        cell_inputs: dict[Cell, CellInput] | None = None,
    ):
        """Block loop for an already assembled sequence (shared by both paths)."""
        if p_frame is None:
            p_frame = self.p_frame_for(layout)
        if not p_frame and self.checkpoint_blocks and torch.is_grad_enabled():
            raise RuntimeError(
                "I-frame forward under gradient checkpointing: the P-only flags are "
                "restored before backward, so the recompute would differ; run the "
                "I frame under torch.no_grad()"
            )
        if p_frame and self.input_adapter is not None:
            # token-embedding space, before block 0 (PLAN_r03 §2.2)
            weight_dtype = self.input_adapter[0].weight.dtype
            delta = self.input_adapter(x.to(weight_dtype))
            x = x + delta.to(x.dtype)
        if p_frame and self.resid_adapter is not None and cell_inputs is not None:
            x = self._apply_resid_adapter(x, layout, cell_inputs)
        key = self.register_rope(layout)
        attn = self.build_attn(layout, x.shape[0])
        step = AdapterStep.for_frames(
            self.grid,
            self.plan,
            layout,
            layout.frames,
            geometry=self.geometry,
            cache=cache,
            capture_cells=capture_cells,
        )
        step.rope = self.frame_rope()
        step.capture_detach = capture_detach
        if not capture:
            # eval decodes a frame once per scale; only the final pass (all
            # cells present) may write the adapter cache
            step.capture_cells = ()
        blocks = self.model.unregistered_blocks
        schedule = list(key)
        rope = self.model.rope2d_freqs_grid
        cond = text.cond_BD_or_gss
        ca_kv = text.ca_kv

        _stats: dict = {}
        _ckpt_blocks = self.checkpoint_blocks if checkpoint_blocks is None else checkpoint_blocks
        with lora_enabled(self.lora.values(), p_frame):
            with self.autocast():
                h = run_blocks(
                    x,
                    blocks,
                    step_fn=lambda block, tensor: call_block(
                        block,
                        tensor,
                        cond,
                        ca_kv,
                        attn,
                        schedule,
                        rope,
                        step=step,
                        adapters=self._adapter_by_layer,
                        layout=layout,
                        layer=self._layer_of(block),
                        checkpoint_blocks=self.checkpoint_blocks,
                    ),
                    checkpoint_blocks=_ckpt_blocks,
                    stats=_stats,
                )
        if os.environ.get("WAVEAR_MEM_DEBUG"):
            import torch as _t

            print(
                f"[memdbg] frames={layout.frames} p_frame={p_frame} "
                f"x_req_grad={x.requires_grad} ckpt={_stats.get('ckpt', 0)} "
                f"plain={_stats.get('plain', 0)} "
                f"peak={_t.cuda.max_memory_allocated() / 2**30:.1f}GiB",
                flush=True,
            )
        logits = self._logits(h, text.cond_BD, p_frame)
        if p_frame and self.p_bias is not None:
            logits = self._apply_p_bias(logits, layout, cell_inputs, h)
        return logits, h, layout

    def _apply_p_bias(
        self, logits: torch.Tensor, layout: VideoLayout, cell_inputs=None, h=None
    ) -> torch.Tensor:
        """r05: turn the head's ``p(b)`` into ``p(d)``, then add the static table.

        ``d = b XOR b_prev``, so ``p(d=1) = p(b=1)`` when ``b_prev = 0`` and
        ``p(d=1) = 1 - p(b=1)`` when ``b_prev = 1``; in logit space that is exactly
        **swapping the two class logits** where ``b_prev = 1`` (parameter-free).
        Without it the head -- which was trained on absolute bits -- would be read
        as ``p(d)`` and step 0 would sit near 1 bit/bit instead of r03's 0.70,
        which a 50-step gate cannot recover from and would misread as failure.

        ``p_bias[k]`` is then added as ``logit1 += c/2, logit0 -= c/2`` (c = 0 at
        init is a bit-identical no-op).
        """
        from .model import _scatter

        updates: list[tuple[slice, torch.Tensor]] = []
        for cell in layout.ranges:
            k, t = cell
            if self.plan.is_i(t):
                continue
            sl = layout.token_slice(cell)
            chunk = logits[:, sl]
            shape = chunk.shape
            pairs = chunk.reshape(shape[0], shape[1], -1, 2)
            l0, l1 = pairs[..., 0], pairs[..., 1]
            flip = None
            if cell_inputs is not None:
                item = cell_inputs.get(cell)
                if item is not None and item.ref_s is not None:
                    flip = (item.ref_s > 0).flatten(2).transpose(1, 2)  # (B,N,d)
            if flip is None:
                # silent fallback would read the head as p(b) and quietly undo
                # r05 (PLAN_r05 P2).  A P cell always has a previous code.
                raise RuntimeError(
                    f"{cell}: residual_bits needs b_prev (cell_inputs/ref_s); "
                    "got none -- the caller dropped the reference streams"
                )
            d1 = torch.where(flip, l0, l1)
            d0 = torch.where(flip, l1, l0)
            offset = self.p_bias[k].to(pairs.dtype) / 2.0          # (d_bits,)
            if self.flip_correction is not None:
                # g_phi(h_cell, embed(ref_s)) -> (B, N, 1), broadcast over bits
                if h is None:
                    raise RuntimeError("flip_correction needs the hidden state `h`")
                h_cell = h[:, sl]
                item = cell_inputs[cell] if cell_inputs is not None else None
                ref = (
                    self.embed(item.ref_s).to(h_cell.dtype)
                    if item is not None and item.ref_s is not None
                    else torch.zeros_like(h_cell)
                )
                g = self.flip_correction(h_cell.to(h_cell.dtype), ref)
                offset = offset + (g.to(pairs.dtype) / 2.0)
            out = torch.stack([d0 - offset, d1 + offset], dim=-1)
            updates.append((sl, out.reshape(shape)))
        return _scatter(logits, updates) if updates else logits

    def _apply_resid_adapter(
        self, x: torch.Tensor, layout: VideoLayout, cell_inputs: dict[Cell, CellInput]
    ) -> torch.Tensor:
        """M1: per-cell ``x += ResAdapter([x, embed(ref_s), embed(ref_l), embed(corr)])``."""
        from .model import _scatter

        updates: list[tuple[slice, torch.Tensor]] = []
        for cell in layout.ranges:
            item = cell_inputs.get(cell)
            if item is None or item.ref_s is None:
                continue
            sl = layout.token_slice(cell)
            x_cell = x[:, sl]
            # `word_embed` is bf16 on the 2B while `x` is fp32 (embed(same) is
            # bf16 but the fp32 role embeddings promote it), so every stream is
            # cast to x's dtype: torch.cat does not promote, and a mixed cat is
            # a hard error deep inside the first forward.
            def _stream(value):
                return None if value is None else self.embed(value).to(x_cell.dtype)

            streams: list[torch.Tensor | None] = [_stream(item.ref_s)]
            if self.resid_streams >= 3:
                streams.append(_stream(item.ref_l))
            if self.resid_streams >= 2:
                streams.append(_stream(item.corr))
            # Run M1 in the trunk's compute dtype.  At W=8 / 720p the 4C concat is
            # 1.4 GiB in fp32 and 0.7 GiB in bf16; r03 already peaked at 79.15 GiB
            # reserved of 80, so this is what keeps a 1000-step run off the wall.
            if self.bf16:
                compute = torch.bfloat16
                streams = [None if st is None else st.to(compute) for st in streams]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    delta = self.resid_adapter.delta(x_cell.to(compute), streams)
            else:
                weight_dtype = self.resid_adapter.proj[0].weight.dtype
                delta = self.resid_adapter.delta(x_cell.to(weight_dtype), streams)
            updates.append((sl, x_cell + delta.to(x_cell.dtype)))
        return _scatter(x, updates) if updates else x


    def forward(
        self, codes: ClipCodes, text: TextCtx, *, frames=None, prefix=None,
        cache=None, per_frame=None,
    ):
        """Entry for ``DistributedDataParallel`` (DDP only hooks ``forward``)."""
        logits, hidden, layout = self.forward_window(
            codes, text, frames=frames, prefix=prefix, cache=cache, per_frame=per_frame
        )
        return logits, layout

    def _retained_frames(self, t: int) -> set:
        """Frames whose cached hidden must survive after frame ``t`` is done.

        Measured on the real 13-scale / 17-frame BEN plan: every reference with
        Δt >= 2 points at frame 0 (the I anchor), and Δt == 1 is the previous
        frame.  Keeping all 17 frames costs layers x 17 x frame_hidden (~24 GiB
        at 32 adapters); keeping only the frames a future query can still read is
        exact and costs ~3 frames.
        """
        keep = set()
        for t2 in range(t + 1, self.plan.frames):
            if self.plan.is_i(t2):
                keep.add(t2)
                continue
            for k in range(self.grid.num_scales):
                for slot in ref_slots(self.grid, self.plan, (k, t2), geometry=self.geometry):
                    if slot.cell[1] <= t:
                        keep.add(slot.cell[1])
        return keep

    def evict_unread(self, cache: dict, t: int) -> None:
        """Drop cache entries for frames no later query can read.

        Call this after frame ``t`` has been published.  Without it the cache
        grows to ``layers x T x frame_hidden`` (~24 GiB at 32 adapters / 17
        frames) even though only the I anchor and the previous frame are ever
        referenced -- measured on the real BEN plan.
        """
        if not cache:
            return
        keep = self._retained_frames(t)
        for bucket in cache.values():
            for cell in [c for c in bucket if c[1] not in keep]:
                del bucket[cell]

    def needed_ref_cells(self, t: int) -> tuple:
        """Cells of frame ``t`` that a *later* frame will read from the cache.

        The cache exists only to serve references; storing every cell of every
        frame costs ``layers x frames x frame_hidden`` -- at 32 adapters and 17
        frames that is ~24 GiB, which is exactly what killed the T=17 eval on a
        24 GiB card.  Keeping only the referenced cells is exact.
        """
        need = set()
        for t2 in range(t + 1, self.plan.frames):
            if self.plan.is_i(t2):
                continue
            for k in range(self.grid.num_scales):
                for slot in ref_slots(self.grid, self.plan, (k, t2), geometry=self.geometry):
                    if slot.cell[1] == t:
                        need.add(slot.cell)
        return tuple(sorted(need))

    def _forward_per_frame(self, codes: ClipCodes, text: TextCtx, layout, cache, ref_flip=None):
        """Run the window frame by frame, keeping the chain rule across frames.

        A fused W-frame window is one 87k-token sequence; torch's uncompiled
        flex_attention materialises the full score tensor there (57 GiB on a
        80G card).  Frames are independent under our masking, so running them
        sequentially with a *non-detached* cache is equivalent (pinned by
        ``test_fused_equals_sequential_with_cache``) and costs W times less
        attention memory.
        """
        outs = []
        hidden = None
        for t in layout.frames:
            # Snapshot the cache for this frame.  With gradient checkpointing the
            # adapter hook runs twice (forward + recompute); if later frames had
            # already written into the shared cache, the recompute would read
            # different references and torch raises CheckpointError ("different
            # number of tensors saved").  A per-frame snapshot makes the frame's
            # forward a pure function of (x, snapshot).
            frame_cache = {
                layer: dict(bucket) for layer, bucket in (cache or {}).items()
            }
            frame_layout = VideoLayout.build(self.grid, self.plan, (t,))
            batch = next(iter(codes.q_by_cell.values())).shape[0]
            dtype = codes.q_by_cell[(0, t)].dtype
            frame_inputs = self.cell_inputs(
                codes, frame_layout, batch, dtype, "cuda", ref_flip=ref_flip
            )
            x = assemble_input(
                frame_layout,
                self.dense,
                frame_inputs,
                embed=self.embed,
                sos=text.sos,
            )
            if self.checkpoint_frames and torch.is_grad_enabled() and x.requires_grad:
                def _one_frame(x_, layout_, cache_, inputs_):
                    # Nested on purpose: the outer checkpoint stores only the
                    # frame input, the inner (block) one keeps the per-layer
                    # attention score matrices from being saved for all 8 frames.
                    return self.forward_from_x(
                        x_, layout_, text, cache=cache_, capture_detach=False,
                        checkpoint_blocks=True, cell_inputs=inputs_,
                    )

                logits_t, hidden, _ = torch.utils.checkpoint.checkpoint(
                    _one_frame, x, frame_layout, frame_cache, frame_inputs,
                    use_reentrant=False,
                )
            else:
                logits_t, hidden, _ = self.forward_from_x(
                    x, frame_layout, text, cache=frame_cache, capture_detach=False,
                    capture_cells=self.needed_ref_cells(t),
                    cell_inputs=frame_inputs,
                )
            # publish this frame's hidden (with graph) for the later frames
            if cache is not None:
                for layer, bucket in frame_cache.items():
                    cache.setdefault(layer, {}).update(bucket)
                # evict frames no later query can read: without this the cache
                # grows to layers x T x frame_hidden (~24 GiB at 32 adapters).
                self.evict_unread(cache, t)
            elif frame_cache:
                cache = frame_cache
            outs.append(logits_t)
        return torch.cat(outs, dim=1), hidden, layout

    def forward_frame(self, codes: ClipCodes, t: int, text: TextCtx, cache: dict):
        """Inference: one frame at a time, references from ``cache``."""
        return self.forward_window(codes, text, frames=(t,), cache=cache)

    # ------------------------------------------------------------------
    # checks (run these before any training)
    # ------------------------------------------------------------------
    def self_check(self) -> dict[str, object]:
        """Assert the assumptions that are cheap to get wrong."""
        model = self.model
        info: dict[str, object] = {}
        info["blocks"] = len(model.unregistered_blocks)
        info["adapter_layers"] = self.adapter_layers
        info["nm0_identity"] = isinstance(model.norm0_ve, nn.Identity)
        if not info["nm0_identity"]:
            raise AssertionError(
                "norm0_ve is not Identity; gates must live in VAE space "
                "(PLAN §3.1) and DenseTemporal(nm0=True) must be used"
            )
        if not getattr(model, "use_flex_attn", False):
            raise AssertionError("model.use_flex_attn must be True (else mask=None leaks)")
        info["cond_drop_rate"] = model.cond_drop_rate
        if model.cond_drop_rate != 0.0:
            raise AssertionError("cond_drop_rate must be 0 (PLAN §3.1)")
        info["tokens_per_frame"] = self.grid.tokens_per_frame
        info["e_time_rows"] = self.max_dt
        if self.plan.etime_size > self.max_dt:
            raise AssertionError("E_time table smaller than the plan requires")
        for name, adapter in self.adapters.items():
            if adapter.max_dt < self.plan.etime_size:
                raise AssertionError(
                    f"adapter layer {name} has max_dt={adapter.max_dt} < "
                    f"plan.etime_size={self.plan.etime_size}; refs at dt>max_dt "
                    "would crash (seen with 129-frame single-GOP clips)"
                )
        info["adapter_max_dt"] = {name: a.max_dt for name, a in self.adapters.items()}

        width = min(2, self.plan.p_per_gop)
        layout = VideoLayout.build(self.grid, self.plan, self.plan.window_at(0, width))
        key = self.register_rope(layout)
        info["rope_key_registered"] = str(key) in model.rope2d_freqs_grid
        info["adapter_rope"] = self._per_frame_rope is not None
        info["window_tokens"] = layout.num_tokens
        if not info["rope_key_registered"]:
            raise AssertionError("RoPE cache was not registered for the window key")
        if not info["adapter_rope"]:
            print("[self_check] WARNING: adapter runs without 2D RoPE (content-only)")
        return info

    @torch.no_grad()
    def compare_i_frame_with_stock(self, codes: ClipCodes, text: TextCtx, label) -> dict:
        """Two-level comparison with ``Infinity.forward`` on one I frame.

        Level 1 compares the assembled **input** (ours vs the stock three
        lines): a mismatch means the assembly is wrong, not the blocks.
        Level 2 compares **logits** end to end: a mismatch with equal inputs
        points at the block kwargs / mask / RoPE.
        """
        t = 0
        layout = VideoLayout.build(self.grid, self.plan, (t,))
        batch = next(iter(codes.q_by_cell.values())).shape[0]
        dtype = next(iter(codes.q_by_cell.values())).dtype
        inputs = self.cell_inputs(codes, layout, batch, dtype, "cuda")
        x_ours = assemble_input(
            layout, self.dense, inputs, embed=self.embed, sos=text.sos
        )

        # stock assembly: one word_embed over all scales but the first
        parts = [
            inputs[(k, t)].same.flatten(2).transpose(1, 2)
            for k in range(1, self.grid.num_scales)
        ]
        x_wo_prefix = torch.cat(parts, dim=1)
        schedule = list(self.schedule_key(layout))
        x_stock = torch.cat(
            (text.sos, self.model.word_embed(self.model.norm0_ve(x_wo_prefix))), dim=1
        )
        for k in range(self.grid.num_scales):
            sl = layout.token_slice((k, t))
            x_stock[:, sl] = x_stock[:, sl] + self.model.lvl_embed.weight[k].to(
                dtype=x_stock.dtype
            )

        # the stock path needs both the tiled RoPE key and an attn_fn for this
        # exact schedule (compile_flex_attn snaps train_h_div_w_list through
        # h_div_w_templates, which does not know 0.5625)
        self.register_rope(layout)
        key = tuple(schedule)
        if key not in self.model.attn_fn_compile_dict:
            self.model.attn_fn_compile_dict[key] = self.build_attn(layout, batch)
        with self.autocast():
            logits_stock = self.model(label, x_wo_prefix, schedule)
        logits_ours, _, _ = self.forward_from_x(x_ours, layout, text)
        return {
            "input_max_abs": float((x_ours - x_stock).abs().max()),
            "logit_max_abs": float((logits_ours - logits_stock).abs().max()),
            "logit_scale": float(logits_stock.abs().max()),
            "tokens": layout.num_tokens,
            "schedule": schedule,
        }


def call_block(
    block,
    h,
    cond,
    ca_kv,
    attn,
    schedule,
    rope,
    *,
    step=None,
    adapters=None,
    layout=None,
    layer=None,
    checkpoint_blocks: bool = False,
):
    """One block of the frozen trunk, with the adapter between SA and FFN.

    Uses the verbatim block copy in ``wavear/block.py`` (hooks are incompatible
    with gradient checkpointing, see that module's docstring).
    """
    from .block import cross_attn_block
    from .model import apply_adapters

    after_sa = None
    if adapters and layer is not None and layer in adapters and step is not None:
        def after_sa(h_sa, _layer=layer):
            return apply_adapters(_layer, h_sa, step, adapters, layout)

    return cross_attn_block(
        block,
        h,
        cond,
        ca_kv,
        attn_fn=attn,
        scale_schedule=schedule,
        rope2d_freqs_grid=rope,
        after_sa=after_sa,
        # block-level checkpointing is done by run_blocks(); only the SA+adapter
        # would be checkpointed here, which would double the recompute
        checkpoint_sa=False,
    )


# ----------------------------------------------------------------------
# Gate 0: a random small trunk (AGENTS §7.1: never debug with the 2B model)
# ----------------------------------------------------------------------
#: ``depth / embed_dim / heads`` copied from ``tools/run_infinity.py``.
MODEL_KWARGS = {
    # Gate-0 default: same size as infinity_layer12, but head_dim = 768/6 = 128.
    # torch flex_attention only supports head_dim in {32, 64, 128, 256}, and the
    # stock layer12/16/24/32/40 presets are 96/96/96/104/112 -- they fail deep
    # inside the kernel with "non power of 2 embedding dimension".
    "infinity_layer12_po2": dict(depth=12, embed_dim=768, num_heads=6, mlp_ratio=4, drop_path_rate=0.1),
    "infinity_layer12": dict(depth=12, embed_dim=768, num_heads=8, mlp_ratio=4, drop_path_rate=0.1),
    "infinity_layer16": dict(depth=16, embed_dim=1152, num_heads=12, mlp_ratio=4, drop_path_rate=0.1),
    "infinity_layer24": dict(depth=24, embed_dim=1536, num_heads=16, mlp_ratio=4, drop_path_rate=0.1),
    "infinity_2b": dict(depth=32, embed_dim=2048, num_heads=16, mlp_ratio=4, drop_path_rate=0.1),
}


def _build_infinity(
    vae,
    *,
    model_type: str,
    pn: str,
    batch_size: int,
    device: str,
    use_flex_attn: bool,
    bf16: bool,
    train_h_div_w_list,
    rope2d_normalized_by_hw: int,
):
    """Construct the trunk (random weights) with the same kwargs as the loader."""
    if model_type not in MODEL_KWARGS:
        raise KeyError(f"unknown model_type {model_type!r}; use {tuple(MODEL_KWARGS)}")
    head_dim = MODEL_KWARGS[model_type]["embed_dim"] // MODEL_KWARGS[model_type]["num_heads"]
    if use_flex_attn and head_dim not in (32, 64, 128, 256):
        raise ValueError(
            f"model_type={model_type!r} has head_dim={head_dim}, which torch "
            "flex_attention does not support (needs 32/64/128/256). Use a "
            "power-of-2 head_dim (e.g. infinity_layer12_po2), or install "
            "flash_attn and run with use_flex_attn=0."
        )
    from infinity.models import Infinity

    infinity = Infinity(
        vae_local=vae,
        text_channels=2048,
        text_maxlen=512,
        shared_aln=True,
        raw_scale_schedule=None,
        checkpointing=None,
        customized_flash_attn=False,
        pad_to_multiplier=1,
        use_flex_attn=use_flex_attn,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=rope2d_normalized_by_hw,
        pn=pn,
        apply_spatial_patchify=0,
        inference_mode=False,
        batch_size=batch_size,
        train_h_div_w_list=list(train_h_div_w_list),
        **MODEL_KWARGS[model_type],
    ).to(device=device)
    if bf16:
        for block in infinity.unregistered_blocks:
            block.bfloat16()
    infinity._wavear_bf16 = bool(bf16)
    return infinity


def _freeze(infinity) -> None:
    infinity.eval()
    infinity.requires_grad_(False)
    infinity.cond_drop_rate = 0.0


def build_random_infinity(
    vae,
    *,
    model_type: str = "infinity_layer12_po2",
    pn: str = "0.06M",
    batch_size: int = 1,
    device: str = "cuda",
    use_flex_attn: bool = True,
    bf16: bool = False,
    train_h_div_w_list=(0.5625,),
    rope2d_normalized_by_hw: int = 2,
):
    """Random small trunk for the Gate-0 code check (AGENTS §7.1)."""
    infinity = _build_infinity(
        vae,
        model_type=model_type,
        pn=pn,
        batch_size=batch_size,
        device=device,
        use_flex_attn=use_flex_attn,
        bf16=bf16,
        train_h_div_w_list=train_h_div_w_list,
        rope2d_normalized_by_hw=rope2d_normalized_by_hw,
    )
    _freeze(infinity)
    return infinity


def load_vae(vae_path: str, vae_type: int = 32, apply_spatial_patchify: int = 0, device: str = "cuda"):
    """Load the tokenizer.

    Inlined instead of ``tools.run_infinity.load_visual_tokenizer`` because that
    module imports ``cv2`` at import time and the cluster image has no libGL.
    """
    from infinity.models.bsq_vae.vae import vae_model

    patch = 8 if apply_spatial_patchify else 16
    channels = [1, 2, 4, 4] if apply_spatial_patchify else [1, 2, 4, 4, 4]
    return vae_model(
        vae_path,
        "dynamic",
        vae_type,
        2**vae_type,
        patch_size=patch,
        encoder_ch_mult=channels,
        decoder_ch_mult=channels,
        test_mode=True,
    ).to(device)


def load_infinity_checkpoint(
    vae,
    model_path: str,
    *,
    model_type: str = "infinity_2b",
    pn: str = "1M",
    batch_size: int = 1,
    device: str = "cuda",
    use_flex_attn: bool = True,
    bf16: bool = True,
    train_h_div_w_list=(0.5625,),
    rope2d_normalized_by_hw: int = 2,
    strict: bool = False,
):
    """Load the released 2B checkpoint without importing ``tools.*``."""
    infinity = _build_infinity(
        vae,
        model_type=model_type,
        pn=pn,
        batch_size=batch_size,
        device=device,
        use_flex_attn=use_flex_attn,
        bf16=bf16,
        train_h_div_w_list=train_h_div_w_list,
        rope2d_normalized_by_hw=rope2d_normalized_by_hw,
    )
    # mmap: the 2B checkpoint is 8.8 GB on CPU; mapping it avoids doubling that
    # in host RAM (a SIGKILL 137 after 7 h looked like a node-level OOM).
    try:
        state = torch.load(model_path, map_location="cpu", mmap=True)
    except RuntimeError:
        state = torch.load(model_path, map_location="cpu")
    state, moved = remap_block_chunk_keys(state, depth=len(infinity.unregistered_blocks))
    if moved:
        print(f"[load_infinity_checkpoint] remapped block_chunks.* keys ({moved} chunks)")
    report = infinity.load_state_dict(state, strict=strict)
    print(
        f"[load_infinity_checkpoint] missing={len(report.missing_keys)} "
        f"unexpected={len(report.unexpected_keys)}"
    )
    if report.missing_keys or report.unexpected_keys:
        # AGENTS §7.1: 2B load must be missing=0 / unexpected=0.  A silent
        # prefix mismatch (checkpoint `block_chunks.N.module.M.*` vs our
        # `blocks.N.*`) once left all 672 block tensors random and trained a
        # random transformer for an hour -- fail before any GPU time.
        raise RuntimeError(
            "checkpoint does not match the model: "
            f"missing={len(report.missing_keys)} unexpected={len(report.unexpected_keys)}"
            f"; missing[:3]={report.missing_keys[:3]}"
            f"; unexpected[:3]={report.unexpected_keys[:3]}"
        )
    print("[load_infinity_checkpoint] missing=0 unexpected=0")
    import gc

    del state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _freeze(infinity)
    return infinity


def remap_block_chunk_keys(state: dict, depth: int) -> tuple[dict, int]:
    """Rewrite ``block_chunks.<c>.module.<m>.*`` to ``blocks.<c*per+m>.*``.

    The released 2B checkpoint was saved with ``block_chunks=8``; we build with
    ``block_chunks=1`` (our loop iterates ``unregistered_blocks``), so every
    block key mismatched.  Returns the remapped state and the chunk count found.
    """
    import re

    pattern = re.compile(r"^block_chunks\.(\d+)\.module\.(\d+)\.")
    chunks = [int(m.group(1)) for key in state if (m := pattern.match(key))]
    if not chunks:
        return state, 0
    n_chunks = max(chunks) + 1
    if depth % n_chunks:
        raise ValueError(
            f"checkpoint has {n_chunks} block chunks, model depth {depth} is not divisible"
        )
    per = depth // n_chunks
    out: dict = {}
    for key, value in state.items():
        match = pattern.match(key)
        if match is None:
            out[key] = value
            continue
        chunk, offset = int(match.group(1)), int(match.group(2))
        out[f"blocks.{chunk * per + offset}.{key[match.end():]}"] = value
    return out, n_chunks


# ----------------------------------------------------------------------
# save / resume of the *new* parameters only (Gate 0 asserts save->resume)
# ----------------------------------------------------------------------
def new_parameter_state(module) -> dict:
    state = {}
    for name in (
        "dense", "roles", "adapters", "e_time", "e_type", "e_start",
        # r03 tokenizer-interface modules
        "input_adapter", "p_head", "lora",
        # r04 differential reference (s0/a/b live here, not only in calib.json:
        # "stream + ckpt" must stay sufficient -- PLAN_r04 I4)
        "resid_adapter", "p_bias",
    ):
        sub = getattr(module, name, None)
        if sub is None:
            continue
        if isinstance(sub, nn.Parameter):
            state[name] = sub.detach().cpu()
        else:
            for key, value in sub.state_dict().items():
                state[f"{name}.{key}"] = value.detach().cpu()
    return state


def save_new_parameters(
    module,
    path: str,
    extra: dict | None = None,
    *,
    optimizer=None,
    step: int | None = None,
) -> str:
    """Milestone checkpoint: new parameters (+ optimizer state for the 2-stage run).

    AGENTS §7.8 keeps only three milestones; the optimizer state is what lets
    the second job (500 -> 1000) resume the schedule instead of restarting it.
    """
    import os as _os

    _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
    blob = {
        "state": new_parameter_state(module),
        "extra": extra or {},
        "adapter_layers": getattr(module, "adapter_layers", ()),
        "geometry": getattr(module, "geometry", None),
        "step": int(step) if step is not None else None,
    }
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    torch.save(blob, path)
    return path


def load_optimizer_state(optimizer, path: str) -> bool:
    """Restore optimizer state if the checkpoint carries it (resume path)."""
    blob = torch.load(path, map_location="cpu")
    state = blob.get("optimizer") if isinstance(blob, dict) else None
    if not state:
        return False
    optimizer.load_state_dict(state)
    return True


def checkpoint_step(path: str) -> int | None:
    blob = torch.load(path, map_location="cpu")
    step = blob.get("step") if isinstance(blob, dict) else None
    return int(step) if step is not None else None


def load_warm_start(
    module, path: str, *, allow_new_prefixes: tuple[str, ...] = ("resid_adapter.", "p_bias")
) -> dict:
    """Load an *earlier* milestone that predates the r04 modules (warm start).

    ``load_new_parameters(strict=True)`` is right for ``--resume`` (same run),
    but r04 starts from an r03 best milestone, which legitimately has no
    ``resid_*`` keys.  Anything else missing, or anything extra, still fails:
    a silent partial load is exactly how a Gate-1 runs a random model.
    """
    blob = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = blob["state"] if isinstance(blob, dict) and "state" in blob else blob
    current = new_parameter_state(module)
    unexpected = sorted(set(state) - set(current))
    missing = sorted(set(current) - set(state))
    hard_missing = [k for k in missing if not k.startswith(allow_new_prefixes)]
    if unexpected or hard_missing:
        raise KeyError(
            f"warm start mismatch: missing={hard_missing[:5]} unexpected={unexpected[:5]}"
        )
    for key, value in state.items():
        if tuple(value.shape) != tuple(current[key].shape):
            raise ValueError(
                f"shape mismatch for {key}: checkpoint {tuple(value.shape)} "
                f"vs module {tuple(current[key].shape)}"
            )
    target: dict[str, dict] = {}
    for key, value in state.items():
        name, _, rest = key.partition(".")
        sub = getattr(module, name, None)
        if rest and sub is not None and not isinstance(sub, nn.Parameter):
            target.setdefault(name, {})[rest] = value
        else:
            with torch.no_grad():
                sub.copy_(value)
    for name, sub_state in target.items():
        getattr(module, name).load_state_dict(sub_state)
    return {
        "loaded": len(state),
        "missing_fresh": missing,
        "step": blob.get("step") if isinstance(blob, dict) else None,
    }


def load_new_parameters(module, path: str, *, strict: bool = True) -> dict:
    """Load only the new parameters; assert the key/shape contract."""
    blob = torch.load(path, map_location="cpu")
    state = blob["state"] if isinstance(blob, dict) and "state" in blob else blob
    current = new_parameter_state(module)
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    if strict and (missing or unexpected):
        raise KeyError(
            f"parameter mismatch on resume: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    for key, value in state.items():
        if key in current and tuple(value.shape) != tuple(current[key].shape):
            raise ValueError(
                f"shape mismatch for {key}: checkpoint {tuple(value.shape)} "
                f"vs module {tuple(current[key].shape)}"
            )
    target = {}
    for key, value in state.items():
        name, _, rest = key.partition(".")
        sub = getattr(module, name, None)
        if rest and sub is not None and not isinstance(sub, nn.Parameter):
            target.setdefault(name, {})[rest] = value
        else:
            with torch.no_grad():
                sub.copy_(value)
    for name, sub_state in target.items():
        getattr(module, name).load_state_dict(sub_state)
    return {
        "missing": missing,
        "unexpected": unexpected,
        "step": blob.get("step") if isinstance(blob, dict) else None,
    }
