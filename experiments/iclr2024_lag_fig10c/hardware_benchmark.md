# 硬件与吞吐基准（ICLR 2024 Fig.10(c) 复现）

## 1. 实测硬件与软件环境

| 项目 | 实测值 |
|---|---|
| GPU | 1 × NVIDIA GeForce RTX 4090 D（24,564 MiB），容器仅暴露 GPU 0；驱动 595.71.05 |
| CUDA / PyTorch | CUDA 12.8；PyTorch 2.8.0+cu128；Python 3.12.3（conda env `harl`） |
| CPU | Intel Xeon Platinum 8481C；cgroup `cpu.max = 1600000 100000` → **16 核配额** |
| RAM | cgroup `memory.max = 85,899,345,920`（80 GiB）；宿主 MemTotal ~1 TiB |
| 磁盘 | `/root/autodl-tmp` 50G，可用 46G |
| 仿真器 | JSBSim 1.1.6（GitHub build 320） |
| 工作分支/提交 | `repro/iclr2024-lag-fig10c-20261217`；正式训练启动 commit `323be47`（含 act.py 修复） |

- LAG 瓶颈是 CPU 侧 JSBSim env workers；GPU 只在 MLP 前向/更新时短暂使用。
- **显存前置问题与修复**：MAPPO/HAPPO 的 MultiDiscrete 熵广播 bug 使单进程临时张量
  ~4.8 GB、caching allocator 保留 ~15.8 GB 显存；修复 `harl/models/base/act.py`
  （F-GPU-MEM-BUG）后单进程显存 ~0.4–0.8 GB（1-iteration probe 与 HAPPO 实测）。
  该修复在 `entropy_coef=0` 下与修复前 1-iteration 参数逐元素一致（maxdiff=0.0），
  从而多算法并发在 1×24 GB GPU 上可行。

## 2. 单算法吞吐基准（solo，20 rollout threads）

方法：使用正式 `configs/<algo>_seed1.json`，CLI 缩短 `num_env_steps` 做 benchmark；
`HARL_PROFILE_JSONL` 记录 wall-clock 分段（`profile.jsonl`），外部 `date` 记录总耗时。
命令/日志见 `logs/bench_*_solo.log`、`logs/bench_*_solo_profile.jsonl`。

| 算法 | 基准预算 | 外部 wall | profiler elapsed | rollout/iter | train/iter | eval 耗时 | 纯训练吞吐 | 按此估计 10M+全部 eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAPPO（修复前 1 次，训练段略慢） | 100K = 5 iter | 283 s | 279.55 s | 均值 40.56 s（37.36–44.35） | 均值 1.28 s | 1 次 63.67 s | 463.2 env steps/s（不含 eval） | ~6.3 h |
| MAPPO（修复后 1-iter probe） | 20K = 1 iter | — | 45.73 s | 41.71 s | 0.68 s（compute 0.41） | 无 | ~460 steps/s | 同量级；GPU ~0.4 GB |
| HAPPO（修复后） | 100K = 5 iter | 285 s | 280.93 s | 均值 41.44 s（38.59–45.53） | 均值 0.65 s（稳态 0.39–0.62） | 1 次 63.38 s | 459.7 env steps/s（不含 eval） | ~6.4 h |
| HASAC（修复后，`use_valuenorm=False, use_huber_loss=False`） | 60K + 10K warmup = 70K interactions，1 次 eval | 341 s | 338.60 s | 3000 loops 总耗时 249.43 s（action 24.22 + env 94.15 + insert 1.11 + train 129.95） | 3000 次 train() 共 129.95 s（0.0433 s/次；critic 0.0094、actor 0.0295） | 1 次 67.40 s（40 eps/20 threads） | 240.5 env steps/s（纯训练 loop）；含 warmup/eval 206.7 | **~12.5 h**（loop 11.55 h + 50 次 eval 0.94 h + warmup/startup） |

补充：
- HASAC 的更新语义（官方代码）：`update_num = update_per_train × train_interval = 50`，
  每 50 loops 执行 50 次 `train()`（batch=1000），即约每 loop（20 env steps）1 次更新；
  10M 共 500,000 次更新。每 loop ≈0.0831 s，其中训练 0.0433 s、env 0.0314 s、
  action 0.0081 s；benchmark 实测 train_calls=3000/3000 loops。
- 评估口径：MAPPO/HAPPO 每 0.5M env steps 评 20 回合/10 线程（实测 63.4–63.7 s/次，
  20 次 ≈21 min）；HASAC 每 0.2M env steps 评 40 回合/20 线程（67.4 s/次，50 次 ≈56 min）。
- `torch_threads=2`（官方 issue #26 为 4）：修复后单次 PPO 更新 train_s 仅 0.4–0.7 s，
  占 20K 步迭代（~42 s）的 ~1.5%，2 线程足够并减少与 20 个 env worker 的竞争。
- 单算法 CPU：MAPPO/HAPPO solo 20 workers 时合计约 10–11 核/16 核；HASAC 因
  action/train 串行主进程开销，worker 平均占用较低，但 loop 总时长为 ~0.083 s。

## 3. 并行方案实测与可行性

### 3.1 方案 A：三算法同卡并发（实测）

`scripts/bench_concurrency_probe.py mappo happo hasac`（三算法同时各 20K training
env steps，eval 关闭）实测：
- MAPPO：rollout 95.85 s、compute 1.11 s、train 1.21 s → 20K 步迭代历时 ~98.2 s，
  **171.9 steps/s**（solo 463.2 的 37.1%）；external wall 119.9 s。
- HAPPO：rollout 94.43 s、compute 1.12 s、train 1.22 s，**174.2 steps/s**
  （solo 459.7 的 37.9%）；external wall 119.9 s。
- HASAC：1000 loops probe 全程 wall 168.2 s；其中与两个 PPO 重叠的第 1 个 500-loop
  区间耗时 72.7 s（0.145 s/loop，约为 solo 0.0831 s/loop 的 57%），PPO 退出后的
  第 2 个 500-loop 区间 37.26 s（10K env steps → 268.4 steps/s，恢复至 solo 水平）。
  注：脚本汇总的 `aggregate_steady_fps=614.5` 把 HASAC 的恢复区间计入，**不能**当作
  稳态三路并发总吞吐；重叠区间实际总吞吐约 172+174+138（HASAC 10K/72.7s）≈484 steps/s。
- 资源峰值：cgroup 累计平均核数 15.65 / 16（饱和）；cgroup 内存 15.01 GiB / 80 GiB；
  GPU 显存 1832 MiB / 24 GiB。
- 推算：若三路同跑，MAPPO/HAPPO 各需 10M/172 ≈16.2 h 纯训练，再加 20 次 eval
  （并发下每次更慢），且 HASAC 也被拖慢；总完成时间逼近/超过 23:01 停止线，余量很小，
  且 HASAC 这一关键算法可能无法完成 10M。**方案 A 不作为最终方案。**

### 3.2 方案 B：两两并行、HASAC 持续 + 基线接力（实测 2-way + 推算）

`scripts/bench_concurrency_probe.py mappo hasac` 实测（MAPPO 1 iter 20K；
HASAC 10K warmup + 1000 loops，取后 500 loops 稳态）：
- MAPPO：rollout 58.34 s、compute 0.68 s、train 0.98 s → 60.0 s/iter，
  **333.4 steps/s**（solo 463.2 的 72.0%）；含启动的 external wall 71.5 s。
- HASAC：稳态 Δ10,000 env steps / 41.36 s = **241.8 steps/s**，与 solo 纯 loop
  240.5 steps/s 基本一致（warmup 从 15.49 s 增至 24.46 s，受初期争用影响）；
  每 500 loops 分段：action 3.94 s、env 15.81 s、train 21.37 s。
- 资源峰值：cgroup 累计平均核数 ~14.76 / 16；cgroup 内存 10.93 GiB / 80 GiB；
  GPU 显存 1111 MiB / 24 GiB（说明两路并发在 1 GPU + 16 核 cgroup 内可行，无 OOM）。
- 推算（以 04:05 启动）：Stage 1 HASAC+MAPPO，MAPPO 约 500×60 s + 20 次 eval
  ≈8.8 h（约 12:55 完成）；HASAC 持续运行约 12.8 h（约 16:50 完成）；Stage 2 在
  MAPPO 完成后启动 HAPPO，与 HASAC 并行约 3.9 h（按 72% 速度）再单独运行剩余
  ~3.5 h，预计约 20:30 全部完成（距 23:01 停止线约 2.5 h 余量）。
  **方案 B 选择：HASAC + MAPPO 先并行，MAPPO 成功后由 `stage2_stager.py` 自动启动
  HAPPO，HASAC 全程不停。**

### 3.3 方案 C：三个顺序运行（不可行）

按 solo 实测：MAPPO ~6.3 h + HAPPO ~6.4 h + HASAC ~12.5 h ≈ **25.2 h**，
超过 04:05→23:01 的有效训练窗口（~18.9 h），方案 C 不可行。

### 3.4 最终方案与时间线

- **最终选择：方案 B（HASAC+MAPPO 并行，HAPPO 等 MAPPO 完成后自动接力）**。
  理由（实测依据）：
  1. 方案 A 三路并发使 20 核需求挤入 16 核 cgroup，PPO 吞吐掉到 solo 的 37–38%、
     HASAC 重叠段掉到 ~57%，MAPPO/HAPPO 10M+eval 逼近停止线；不可取。
  2. 方案 C 顺序总时长 ~25.2 h > 有效训练窗口 ~18.9 h；不可行。
  3. 方案 B 两路并发实测 cgroup 平均核数 ~14.76/16，峰值内存 10.93 GiB，GPU 1.11 GB；
     MAPPO 333 steps/s（72% solo），HASAC 稳态 ~242 steps/s（与 solo 一致），
     预计 04:05 启动后 MAPPO ~12:55 完成，HAPPO 自动接力后 ~20:30 完成，
     HASAC ~16:50 完成，全部早于 23:01 停止线（余量约 2.5 h）。
- 预计所有三项在 23:01 停止线前完成；若出现异常/延迟，`watchdog.py` 在 23:01:34
  自动停止训练，`plot_results.py` 以实际步数出图并如实标记 partial，不填充数据。
