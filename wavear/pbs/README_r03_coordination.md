# r03 协作边界（AR eval 线 ↔ r03 训练线）

> 2026-12-11。目的：两条线同时改 `wavear/` 时不要互相踩。
> 规则只有一条：**按文件归属改，改完先在 `git pull --rebase cluster main` 之上提交，不 force push。**

## 文件归属

| 归属 | 文件 | 说明 |
|---|---|---|
| **r03 训练线（fork）** | `wavear/train.py`、`wavear/infinity_trunk.py`、`wavear/tokenizer.py`、`wavear/model.py`、`wavear/config.py`、`wavear/lora*.py`、`wavear/pbs/run_r03.sh`、`wavear/pbs/train_*.pbs` | AR eval 线**不改**；只调用 |
| **AR eval 线（本文件）** | `wavear/pbs/eval_r03_*.sh`、`wavear/pbs/eval_r03_*.pbs`、`wavear/eval.py`、`wavear/eval_metrics.py`、`wavear/pbs/eval_sweep.sh` | 训练线**不改**；只读 |
| 公共 | `tests/`、`wavear/pbs/model_args_2b.json`、`wavear/data.py` | 改之前先在 issue/聊天里说一句 |

## 已落地（eval 线，`854a0a7`）

- `eval_r03_gate.sh`：T3 pin 变成**默认值**（之前默认空 = 会用 2D VAE 评 T3 ckpt）；`:-` 也覆盖显式空值。
- `eval_r03_t3_base.sh/.pbs`：T3-20k + 冻结 2B（γ=0）的基线，k8/k10/k13 × Beauty+Bosphorus，A800 `1:S`。这是 r03 的**对照分母**（r01/r02 是 2D VAE，不可比）。

## 约定

1. 训练线正在跑的 job 从 `/ghome/zhaojy/tasks/Infinity` 读代码；eval 线跑之前先 `git log -1` 记 commit，保证报告里能对上。
2. 我（eval 线）在 250 / 500 / 1000 步各跑一次 gate，**不改任何训练参数**；gate 结论写进 `docs/groups/ar/RESULT.md`（本地）并在 commit message 里带一段摘要。
3. 两边都只 `qsub` 自己的 pbs；不 `qdel` 别人的 job；不覆盖 `exp/ar/v1_720p_r03/r01/` 下任何已有文件（eval 只写 `eval_*` 子目录）。
4. T3 pin 唯一可信源：`ckpt_step20000.pth` + sha `9d82e6f3…`。任何一方要换 pin，先在聊天里说。
