# PBS 模板（只给正式 run）

**Gate 0 / Gate 1 不走这里，也不 qsub**（AGENTS §7.1）：它们在 G121 上交互式跑
`python -m wavear.train ...`，日志进 `exp/<run_id>/`。

## 文件

| 文件 | 用途 |
|---|---|
| `train_probe_1gpu.pbs` | 正式 run，1×A800 80G（`1:S`） |
| `train_probe_4gpu.pbs` | 正式 run，4×A800 80G（`4:Q`），torchrun 4 进程 |
| `run_probe.sh` | 两个 pbs 共用的启动逻辑（变量、日志、torchrun/单卡分支） |
| `model_args_2b.json` | 加载 2B 的参数（与 `tools/reproduce.py` 一致） |

## 用前必须改

- `run_probe.sh` 里的 `FRAMES_DIR`（环境变量，**没有默认值**）。
- `FRAMES_DIR` / `PN` / `WINDOW` / `STEPS` / `K_TX` 都是环境变量；`4gpu.pbs` 用
  `env NPROC=4 bash …` 传入（`startdocker -c` 不经过 shell）。
- `model_args_2b.json` 的权重要路径。

## 红线

- 提交只 `qsub xxx.pbs`，不写 `-q`；镜像必须 `bit:5000/` 开头。
- 脚本里**绝不**赋值 `CUDA_VISIBLE_DEVICES`（由调度器注入，torchrun 只读 `LOCAL_RANK`）。
- 首行 `cd $PBS_O_WORKDIR`；日志落 `/gdata1/zhaojy/exp/ProjectInfinity/`。
- 大文件、checkpoint 放 `/gdata1`，不放 `/ghome`。

## 多卡说明

DDP 是**数据并行**：每张卡都放一份完整的冻结 2B，只同步新参数（adapter/gate）的梯度。
它解决吞吐，**不解决单卡显存**。如果 720p 在 80G 上仍 OOM，正确做法是分片
（FSDP / ZeRO-2/3），不是加卡。
