# wavear — Infinity 上的 wavefront 时空 AR：v1 接口定义

这个包只定义 **token grid、cell order、context、attention mask**。
它不碰 Infinity 模型、VAE、熵编码器，所以可以纯 CPU 单测，也可以被
image / video 实验共用。

## 1. 术语

```text
cell    = (k, t)     scale k, frame t
token   = cell 内的一个空间位置；cell 有 h_k * w_k 个 token
order   = 所有 cell 的一个排列；决定 AR 的 factorization
context = 目标 cell 可以 attend 的 cell 集合
prefix  = 传输 / 已解码的 cell 集合
state   = 喂给 AR 的 code-sum 所包含的 cell 集合
```

一个 cell 内的 token 在 v1 里是**并行**的（和 Infinity 的 scale-block 一致），
所以 `token_mask` 默认让同一 cell 内的 token 互相可见。

## 2. 三种 order

| 名称 | 代码 | 顺序 | 延迟 | 用途 |
|---|---|---|---|---|
| A | `frame_major` | `t` 外层，`k` 内层 | 1 帧 | ProGVC-style baseline |
| B | `wavefront` | `n = k + t` 外层，`k` 内层 | ~K 个 scale | 主实验 |
| C | `grouped_low_delay` | 帧组 G；组内 coarse 先、fine 按 `k+t` | G 帧 | low-delay 变体 |
| C2 | `scale_major` | `k` 外层，`t` 内层 | 全部帧 | offline 上限 / 对照 |

`wavefront(tie="k")` 和 `wavefront(tie="t")` 都是合法 wavefront，
区别是同一对角线内的 tie-break；**每个实验必须固定一个**，否则 A/B 不可比。

> `T=1` 时 A / B / C2 都退化成 `scale_major`；image 实验请用
> `context="causal"`（或明确把稀疏 context 当作消融），不要把
> `wavefront_context` 当成 Infinity 的 full causal。

## 3. context

```text
D = 前 depth 条对角线 (k + t = n-1, ..., n-depth)
S = 同尺度历史     (k, t')  t' < t
P = 上一尺度历史   (k-1, t') t' < t
I = (0, 0) 的 I 帧 anchor
```

| 名称 | 代码 | 集合 |
|---|---|---|
| B 的 context | `wavefront_context` | `D` |
| BEN 的 context | `ben_context` | `D ∪ S ∪ P ∪ I` |
| 标准 AR baseline | `causal_context` | order 中 target 之前的所有 cell |
| auto | `resolved_context` | A/C2 → causal；B/C → ben |

`causal_context` 用于 A / C2 的 baseline；`wavefront_context` / `ben_context`
用于 B。**不要**把 `causal_context` 用在 B 上，否则 B 就退化成 A。

## 4. mask

cell 级 adjacency 是 canonical 表示：

```python
adj = cell_adjacency(grid, order, ben_context)   # [num_cells, num_cells]
```

token 级有两个出口：

```python
layout = TokenLayout.from_grid(grid, order)
dense  = token_mask(layout, adj)                 # 小 grid / 单测
mod    = token_mask_mod(layout, adj, device="cuda")  # FlexAttention
```

`dense` 是 `[L, L]`；v1 的 256p/33f 大约 1.7 万 token，dense 会到 3 亿 bool，
所以真实训练请用 `token_mask_mod` + `create_block_mask`。
`token_mask` 有 `max_elements` 保护，需要时显式 `force=True`。

## 5. 训练 contract

对每个 cell `(k, t)`：

```text
input  = AR 输入，由 state_cells(k, t) 的 code-sum 构造
target = 该 cell 的 bits
mask   = token_mask_mod / dense
```

- `order` 必须和推理完全一致；训练用 A、推理用 B 会分布不匹配。
- `state_cells` 建议先用 "order 中 target 之前的所有 cell"（full prefix），
  这样和 Infinity 的 `x_BLC_wo_prefix` 语义最接近；context 只控制 attention，
  不控制 state。等 v1 跑通后再试 "state = context" 的稀疏版本。
- teacher forcing 用 GT bits 构造 code-sum；`BitwiseSelfCorrection` 的
  bit flip 可以复用。
- `q_by_cell[cell]` 是 cell **原生 scale** 的量化残差（未上采样）；
  `build_cell_state` 负责上采样 / 累加 / 降到目标 scale。
- loss = 每个 cell 的 BCE / CE，按 token 平均；可选按 scale reweight。

### 5.1 一行构造训练 batch

```python
from wavear import build_batch

batch = build_batch(
    plan,
    q_by_cell,        # {cell: (B, d, h_k, w_k)}
    bits_by_cell,     # {cell: (B, h_k*w_k, d_bits)}
    sos=sos,          # (B, 1, d_in)
    proj=word_embed,  # 可选，例如 Infinity 的 word_embed
)
# batch.x      : (B, L, d_in)
# batch.target : (B, L, d_bits)
# mask         : token_mask_mod(plan.layout, plan.adjacency)
```

`build_batch` 只做拼接，不碰模型；`proj` 可以留到模型里做。

## 6. 推理 / 压缩 contract

```text
prefix = 前 K_tx 个 cell（按 order）
for cell in order:
    if cell in prefix:
        bits = arithmetic_decode(p)
    else:
        bits = sample(p)
    q = indices_to_codes(bits)
    state += upsample(q)
decode(state)
```

- `available` 参数用于把 context 限制在已解码/已生成的 cell 上。
- B 的 prefix 用 `prefix_by_diagonal(grid, n)`；A/C 用 `prefix_from_order`。
- header 至少写：`pn`、`h_div_w`、`frames`、`order`、`K_tx`、`tie`。

## 7. 最小用法

```python
from wavear import build_video_grid, wavefront, ben_context
from wavear.mask import TokenLayout, cell_adjacency, token_mask_mod

grid = build_video_grid("0.06M", frames=33)      # 7 scales x 33 frames
order = wavefront(grid, tie="k")
layout = TokenLayout.from_grid(grid, order)
adj = cell_adjacency(grid, order, ben_context)
mask_mod = token_mask_mod(layout, adj, device="cuda")
```

或者用一个 config 把 A/B/C 都切出来：

```python
from wavear import WaveARConfig
from wavear.mask import token_mask_mod
from wavear.state_builder import build_cell_state

plan = WaveARConfig(
    pn="0.06M", frames=33,
    order="wavefront", tie="k",
    context="ben", state="prefix",
).build_plan()

print(plan.summary())
mask_mod = token_mask_mod(plan.layout, plan.adjacency, device="cuda")
```

`plan.states[cell]` 就是该 cell 的 state 集合；用
`build_cell_state(q_by_cell, grid, cell, plan.states[cell])` 得到 AR 输入。
它在最后一个 scale 的分辨率上累加 code，再降到目标 scale，和 Infinity 的
`cum_var_input` 一致。

## 7.1 一键 smoke

```bash
python -m wavear.smoke --frames 5 --dense
python -m wavear.smoke --order grouped --context ben --frames 9
```

## 8. v1 不包含

- 3D VAE / temporal VAE（v1 用 per-frame 2D VAE）
- 熵编码器（先 NLL，后接 range coder）
- RDOQ / joint bit-plane coder / gain / hyperprior
- refiner（先不上，避免掩盖 AR 问题）
- FlexAttention 的 block mask 编译（`token_mask_mod` 已给出，接入在训练脚本里做）

## 9. 单测

```bash
python -m pytest tests/test_wavear.py -q
```
