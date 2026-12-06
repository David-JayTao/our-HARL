# 硬件基准与训练成本模型

日期：2026-12-06
数据来源：
- 本机实测：`experiments/2026-12-06/analysis/bench_*.jsonl`、冒烟实验 `profile.jsonl`、
  `analysis/system_monitor.csv`；
- 论文对照：论文官方仓库 `results/**/logs/events.out.tfevents.*` 的 wall_time，
  以及 `trainloss.txt` 中的 FPS。

所有时间均为 wall-clock；不依赖日志 FPS 推断。

---

## 1. 本机配置（FACT）

| 项 | 值 |
|---|---|
| GPU | 3 × NVIDIA GeForce RTX 4090D，24GB，驱动 595.71.05，CUDA 13.2 |
| GPU 峰值功耗 | 425 W/卡 |
| CPU（宿主） | 2 × Intel Xeon Platinum 8481C，96 物理核 / 192 逻辑核 |
| CPU（容器配额） | `cpu.max = 4800000 100000` → **48 核**；`nproc = 48` |
| cpuset | `0-191`（配额仍是 48） |
| RAM | 1.0 TiB 总；容器 `memory.max = 240 GiB`；实验前使用 ~59 GiB |
| 磁盘 | `/root/autodl-tmp` = 50 GB（可用 47 GB）；根分区 overlay 30 GB（可用 14 GB） |
| OS | Linux 5.15.0-94-generic |
| Python | 3.12.3 |
| PyTorch | 2.8.0+cu128 |
| JSBSim | 1.1.6 |
| Gym | 0.26.2（上游 README 建议 0.21.0；仅用 spaces/seeding，五个任务均验证） |
| numpy | 2.3.2 |

**关键事实**：GPU 利用率在训练中通常 **0–12%**、显存 < 1 GB/job；
瓶颈在 CPU 侧 JSBSim 仿真与主进程的串行数据搬运。这与 SEU-SRTP 在
`docs/training_cost_analysis.md` 中给出的结论一致。

---

## 2. 论文作者机器的反推耗时（参考，不是本机）

从论文仓库 TensorBoard 事件的第一个/最后一个 `wall_time` 计算（含评估与保存）：

| 算法 | 任务 | 预算 | 耗时 | 说明 |
|---|---|---:|---:|---|
| HAPPO | NoWeapon HierarchySelfplay | 1.5M | 2.86 h | 12 rollout threads |
| HAPPO | NoWeapon Selfplay | 1.5M | 2.30 h | 同上 |
| HAPPO | NoWeapon vsBaseline | 1.5M | 2.34 h | 同上 |
| HAPPO | Shoot HierarchySelfplay | 1.5M | 2.90 h | 同上 |
| HAPPO | Shoot HierarchyVsBaseline | 1.5M | 2.84 h | 同上 |
| HASAC | NoWeapon HierarchySelfplay | 700K | 1.35 h | 同上 |
| HASAC | NoWeapon Selfplay | 700K | 1.54 h | 同上 |
| HASAC | NoWeapon vsBaseline | 2M | 3.91 h | 论文 config 为 2M |
| HASAC | Shoot HierarchySelfplay | 700K | 1.62 h | 同上 |
| HASAC | Shoot HierarchyVsBaseline | 2M | 5.11–5.31 h | 两条重复运行 |

论文作者的硬件未知；这些数字只用于判断我们复现规模的合理性，不作为本机性能基准。

---

## 3. HAPPO 单进程线程扩展（实测）

任务：`2v2/NoWeapon/HierarchySelfplay`（4 个受控 agent，层次化控制），
每次迭代 = `episode_length=100` × `n_rollout_threads` 个环境步；
关闭评估，记录 3 次迭代的 rollout wall-clock。

| `n_rollout_threads` | rollout steps | rollout 时间 (s) | FPS | 每线程 FPS |
|---:|---:|---:|---:|---:|
| 4 | 1,200 | 15.78 | 76.0 | 19.0 |
| 8 | 2,400 | 16.42 | 146.1 | 18.3 |
| 12 | 3,600 | 15.98 | 225.3 | 18.8 |
| 16 | 4,800 | 16.88 | 284.4 | 17.8 |
| 20 | 6,000 | 18.13 | 331.0 | 16.6 |

结论（OBSERVATION）：在 20 线程以内近似线性，每线程 17–19 env-steps/s；
主进程的串行开销随线程数缓慢上升，但尚未成为硬上限。

### 3.1 4 泳道并发（每 lane 12 线程）

| lane | FPS |
|---|---:|
| 0 | 225.0 |
| 1 | 227.9 |
| 2 | 218.9 |
| 3 | 216.7 |
| **aggregate** | **888.5** |

结论（FACT）：4 条 12 线程泳道并发时，单 lane 的 FPS 与独占时基本相同
（216–228 vs 225），聚合吞吐近似线性。调度器用满 48 个 rollout worker。

### 3.2 5 泳道并发（每 lane 12 线程）

| lane | FPS |
|---|---:|
| 0 | 219.6 |
| 1 | 229.2 |
| 2 | 213.4 |
| 3 | 209.7 |
| 4 | 210.0 |
| **aggregate** | **1082.0** |

结论（FACT）：5 条 lane 并发时，单 lane 仍保持 210–229 FPS，聚合 1082 FPS；
相对 4 泳道（888 FPS）提升 22%，接近线性。正式 campaign 采用 5 泳道。

---

## 4. HASAC 成本结构（实测）

### 4.1 2 线程冒烟（`profile.jsonl`，1000 次循环 = 2000 env steps）

| 分段 | 时间 (s) | 说明 |
|---|---:|---|
| action selection | 16.63 | 4 个 actor，batch=2 |
| env stepping | 30.61 | 2 个并行 JSBSim |
| replay insert | 0.36 | |
| train（总） | 62.04 | 1000 次 `train()` 调用 |
| — critic | 13.33 | twin Q + target，batch=1000 |
| — actor | 45.48 | 4 个 agent 的序列更新 |
| eval（1 回合，1 线程） | 17.26 | 回合长度 1000 |
| save | 0.01 | 9 个 .pt |

**关键**：HASAC 的时间由**梯度更新**主导，而不是环境；1000 次循环对应
1000 次 `train()`（`train_interval=50` 时每 50 步触发 50 次更新）。

### 4.2 12 线程单进程（`profile.jsonl`，1000 次循环 = 12,000 env steps + 4,000 warmup）

| 分段 | 时间 (s) | 说明 |
|---|---:|---|
| action selection | 15.24 | 4 个 actor，batch=12 |
| env stepping | 31.26 | 12 个并行 JSBSim |
| replay insert | 0.39 | |
| train（总） | 58.72 | 1000 次 `train()` 调用 |
| — critic | 12.46 | |
| — actor | 42.88 | |
| **合计** | **105.6** | 约 **113.6 env FPS**（不含 warmup） |

与 2 线程冒烟对比：环境与动作开销几乎不变（12 线程并行掩盖），
训练开销 58.7 s vs 62.0 s。**HASAC 的速度由更新次数决定，而不是 rollout 线程数**。

按论文配置（700K，12 线程）：
`700,000 / 12 = 58,333` 次循环 × 0.1056 s ≈ **6,160 s = 1.71 h**，
加 5 次评估约 **1.75 h/任务**。

**Campaign 实测（5 泳道并发）**：

| 任务 | train_s/调用 | eval 均值 (s) | 700K wall (h) | 论文同预算 wall (h) |
|---|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | 0.0678 | 约 30 | **2.18** | 1.35 |
| NoWeapon Selfplay | 0.0924 | 19.3 | **2.47** | 1.54 |
| NoWeapon vsBaseline | 0.0452 | 86.6 | **1.60** | 3.91（2M 预算，不可直接比） |
| Shoot HierarchySelfplay | 0.0825 | 78.6 | **2.61** | 1.62 |
| Shoot HierarchyVsBaseline | 0.0517 | 84.9 | **1.86** | 5.31（2M 预算，不可直接比） |

**OBSERVATION**：700K 预算的任务比论文慢约 1.6×（并发与评估竞争）；
两个 vsBaseline 任务按“每百万步”折算与论文接近（2.3–2.7 h/M vs 2.0–2.7 h/M）。
HASAC 的更新频率是每环境步一次，因此其成本主要由 GPU/主进程更新决定，
不是 rollout 线程数。

### 4.3 多泳道并发

HASAC 的并发基准在启动正式 campaign 前未完整跑完（单次 4 泳道测试约需 5 分钟，
为把计算时间留给正式实验而中止）。正式 campaign 的 HASAC 阶段会以 5 泳道运行，
其 `profile.jsonl` 将给出真实的并发下每 1000 次循环耗时；该结果在
`docs/reproduction_results.md` 中报告。

---

## 5. 成本模型

### 5.1 HAPPO

设 `T = n_rollout_threads`，`E = episode_length`，每迭代环境步数 = `T × E`。

- 单次迭代 wall-clock ≈ **5.3–5.6 s**（T=12，E=100，含 collect/env/insert）；
- 训练部分（4 个 actor 序列更新 + 1 个 critic 更新）≈ **0.3–0.5 s/迭代**；
- 评估：论文协议每 25 次迭代一次，20 回合 / 10 线程。单回合 1000 步时
  约 **26 s/次**（按 1 线程 13 s/1000 步、2 波并行）；回合提前结束时更短。
- 1.5M 预算 = 1250 次迭代：
  - rollout：1250 × 5.4 s ≈ **1.88 h**
  - 训练：1250 × 0.4 s ≈ **0.14 h**
  - 评估：50 × 26 s ≈ **0.36 h**
  - **合计 ≈ 2.4 h/任务**（与论文 2.3–2.9 h 同量级）

**Campaign 实测（5 泳道并发，HAPPO 全部完成）**：

| 任务 | rollout_s/迭代 | train_s/迭代 | eval 均值 (s) | 完整 1.5M wall (h) | 论文 (h) |
|---|---:|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | 5.85 | 0.309 | 80.3 | **3.28** | 2.86 |
| NoWeapon Selfplay | 5.97 | 0.357 | 20.0 | **2.51** | 2.30 |
| NoWeapon vsBaseline | 4.42 | 0.169 | 70.2 | **2.60** | 2.34 |
| Shoot HierarchySelfplay | 7.52 | 0.353 | 51.6 | **3.48** | 2.90 |
| Shoot HierarchyVsBaseline | 5.74 | 0.192 | 55.4 | **2.86** | 2.84 |

**OBSERVATION**：5 泳道并发下每个任务比论文作者机慢 5–20%（主要来自评估竞争），
但聚合吞吐显著更高；评估在快速任务上占总 wall 的 20–40%。

### 5.2 HASAC

设 `S = num_env_steps`，`T = n_rollout_threads`，循环步数 = `S / T`；
每 `train_interval=50` 步触发 50 次 `train()`，即平均**每循环步 1 次更新**。

- 每次 `train()`（batch=1000、4 agent 序列）：12 线程实测 58.7 ms
  （critic 12.5 + actor 42.9 + 其他）；
- 700K / 12 线程 = 58,333 次循环 ≈ 58,333 次更新；
- 纯训练 ≈ 58,333 × 0.0587 ≈ **0.95 h**；
- 环境 + 动作 + insert ≈ 58,333 × 0.0469 ≈ **0.76 h**；
- 评估：5 次 × ~20–40 s ≈ **0.05 h**；
- **合计 ≈ 1.7 h/任务**（论文 1.35–1.62 h；差 5–25%，见 LIMITATION）。

### 5.3 全 campaign（10 组、seed=1）

| 项 | 步数 | 估算 |
|---|---:|---:|
| HAPPO 5 任务 × 1.5M | 7.5M | 5 × 2.4 = 12 h 单 lane |
| HASAC 5 任务 × 700K | 3.5M | 5 × 1.8 = 9 h 单 lane |
| 合计 | 11M | **21 h 单 lane** |
| 5 泳道（实测 HAPPO 聚合 1082 FPS） | | HAPPO 阶段 ≈ **2.4 h** |
| HASAC 阶段（5 泳道，按单 lane 1.7 h × 并发折损） | | ≈ **2.3–3.0 h** |
| **campaign 预计** | | **≈ 4.7–5.4 h** |

**实测 campaign 总时长：6.10 h**（2026-12-06 02:42:50 → 08:48:36），
比预估的 4.7–5.4 h 长，主要因为：
- 评估竞争使 eval 均值达到 20–95 s（HAPPO 评估占总 wall 20–40%）；
- HASAC 700K 在并发下约 2.2–2.6 h（论文 1.35–1.62 h）；
- 并行第 6 条创新 lane 与零样本/控制评估额外占用 CPU。
即使如此，仍比单 lane 顺序（约 21 h）快 3.4×，且留下了约 3 小时用于
seed2 与创新实验。

### 5.4 后续一次算法创新实验的成本

以最小可验证实验（1 个任务 × 1 seed）计：

- HAPPO：约 **2.4 h**（1.5M）；若降到 510K，约 **0.9 h**；
- HASAC：约 **1.5–2.0 h**（700K）；若降到 250K，约 **0.7 h**；
- 消融（3 组）× 1 任务 × 1 seed：**3–7 h**。

**本次实测（6–7 lane 并发）**：510K HAPPO 消融单组 **49–56 min**
（a2_critic_epoch3 56.1 min；a3_no_valuenorm 50.9 min），与 0.9 h 的估算一致。
这说明“一个可验证的 510K 消融”在 10h 窗口内可以并行跑 3–4 组。

---

## 6. 瓶颈与调度含义（OBSERVATION / HYPOTHESIS）

1. **FACT**：4 条 12 线程 lane 的 HAPPO 单 lane FPS 不下降；CPU 配额尚有余量
   （worker 平均占空比 ~47%）。
2. **HYPOTHESIS**：主进程的串行 collect/insert 是单 lane 的上限之一；
   增加 lane 比增加单 lane 线程数更能提升总吞吐。
3. **FACT**：HASAC 的更新开销（62 s/1000 次）远大于环境步进（31 s/1000 次）；
   其扩展瓶颈是 GPU/主进程的梯度更新，而不是 JSBSim。
4. **LIMITATION**：本机为共享宿主，外部负载（load average 10–27）会污染
   benchmark；表中的数字是多次运行的量级，不应视为精确常数。

### 6.1 Campaign 稳态资源占用（`system_monitor.csv`）

seed1 campaign 全程（02:42:50–08:48:36）的 15 s 采样统计：

| 指标 | 均值 | p95 | 最大 |
|---|---:|---:|---:|
| GPU0 util | 22.5% | 56.0% | 72% |
| GPU1 util | 16.9% | 44.0% | 76% |
| GPU2 util | 13.9% | 33.0% | 88% |
| 训练进程 CPU 合计 | 3475% | 4066% | 4731% |
| load average (1 min) | 48.7 | 59.5 | 66.9 |
| 容器内存 | 43.8 GB | 48.6 GB | 49.6 GB |

**OBSERVATION**：
- HAPPO 阶段 GPU 仅 8–12%；HASAC 阶段每步一次梯度更新，使全程 GPU 均值
  升至 14–23%，峰值 72–88%，但 GPU 仍不是主瓶颈（更新 batch=1000）。
- CPU 均值约 **35 核**、峰值 47 核；load 峰值 60–67 来自评估风暴与
  第 6 条创新 lane 的叠加，超出 48 核配额，但 campaign 仍按 6.10 h 完成。
- 评估阶段会把单次 eval 从独占的约 26 s 拉长到 50–95 s；评估开销必须
  计入成本模型，而不是只算 rollout FPS。

利用余量，campaign 期间额外并行了一条 12-thread 的方向 B 创新实验
（混合 baseline）与多次零样本/控制评估。

---

## 7. 与 SEU-SRTP 历史测量的对比

| 项 | SEU-SRTP（2026-10-07/08） | 本次 |
|---|---|---|
| 场景 | 2v2 MAPPO，4 agent | 2v2 HAPPO，4 agent（自博弈） |
| 并发 | 9–12 条 lane 共享 48 核 | 4–5 条 lane，每 lane 12 worker |
| 单 lane FPS | 约 75（并发争用下） | 216–228（4 泳道） |
| 环境 API | gymnasium | gym 0.26 |
| 备注 | 主进程日志瓶颈、评估开销 | env worker `torch_threads=1`、profiler 分段 |

差异主要来自**调度与 worker 线程配置**，而不是算法本身；两套环境的每架飞机
仿真成本同量级。SEU-SRTP 的 N-v-N 超线性结论（2v2→10v10 ∝ N^1.64）在本次
2v2 复现中不适用。
