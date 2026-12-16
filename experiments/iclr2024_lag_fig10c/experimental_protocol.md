# 实验协议（ICLR 2024 HASAC Figure 10(c) 复现）

## 1. 目标与范围

- 论文：*Maximum Entropy Heterogeneous-Agent Reinforcement Learning*（ICLR 2024，
  arXiv:2306.10715v6），官方仓库 `https://github.com/PKU-MARL/HARL`。
- 仅复现 Figure 10(c)：LAG **Cooperative Non-weapon（2 agents）**。
  不包含 Figure 10(a)/(b) GRF 任务。
- 算法：MAPPO、HAPPO、HASAC；每个算法 **10,000,000 environment steps**；
  **seed=1**；共 3 个实验、合计 30,000,000 env steps。
- 工作仓库：`/root/autodl-tmp/our-HARL`，分支
  `repro/iclr2024-lag-fig10c-20261217`（基线 commit `ec8eb04`）。
- 历史目录 `experiments/2026-12-06/` 为 2025 LAG 技术报告实验，配置不同，
  本次不读取、不复用其 checkpoint/结果，也不修改其文件。

## 2. 时间预算与资源

- START_TIME：2026-12-17 03:31:34 CST（UTC+8）。
- 硬截止（START+20h）：2026-12-17 23:31:34 CST。
- 计划停止训练（提前 30 min）：2026-12-17 23:01:34 CST；之后只做保存与归档。
- 实测资源（详见 `hardware_benchmark.md`）：
  - GPU：1 × NVIDIA GeForce RTX 4090 D（24,564 MiB），容器仅暴露 GPU 0；
  - CPU：cgroup `cpu.max = 1600000 100000`（16 核配额）；
  - RAM：cgroup `memory.max = 85,899,345,920`（80 GiB），宿主 `/proc/meminfo` ~1 TiB；
  - 工作盘 `/root/autodl-tmp` 46 GB 可用。
- LAG 瓶颈为 CPU 侧 JSBSim（每 env worker 约 0.4–0.5 核）。并发方案由实测吞吐
  与显存决定，记录在 `hardware_benchmark.md`。

## 3. 环境与任务实现

- `--load_config configs/<algo>_seed1.json`；`env_args = {"scenario": "MultipleCombat",
  "task": "2v2/NoWeapon/vsBaseline"}`。
- YAML：`harl/envs/lag/JSBSim/configs/2v2/NoWeapon/vsBaseline.yaml`；任务类
  `HierarchicalMultipleCombatVsBaselineTask`。
- 2 个 RL agents（A0100、A0200）vs 2 个内置 pursue AI 对手（B0100、B0200，固定
  `baseline_model.pt` 低层控制）。
- 观测：单 agent obs 27 维，share_obs 108 维；动作：`MultiDiscrete([3,5,3])`
  高层动作（Δaltitude、Δheading、Δvelocity），低层由固定 baseline 模型执行。
- 奖励：LAG 官方 YAML（`PostureReward_scale=15`、`PostureReward_potential=true`、
  `orientation_version=v2`、`range_version=v3`、`AltitudeReward` 等），红队平均共享奖励。
- 环境 step：`agent_interaction_steps=12`、`sim_freq=60` → 每 env step 0.2 s 仿真；
  `max_steps=1000` → 每回合最多 1000 env steps（200 s 仿真）。
- 本仓库与上游 HARL main `2v2/NoWeapon/vsBaseline` 的 observations/rewards 逐步一致
  （见 `hyperparameter_audit.md` §3）。本复现未改动环境代码/奖励。

## 4. 算法与超参数

- 完整逐项审计与来源分级（A 论文 / B 官方仓库 / C 作者 issue #26 / D 实现默认 /
  E 推断）见 `hyperparameter_audit.md`。
- 初始化与更新超参数采用论文 Table 4/18/19、HARL 官方 YAML、`tuned_configs`
  与 issue #26 的 LAG 专用配置；不采用 2025 技术报告配置。
- HASAC 的 `use_huber_loss` 与 `use_valuenorm`：论文 LAG Table 18 未列；论文四张
  域表（Tables 5/7/13/17）与官方非 SMAC tuned 配置均为 False，HARL `hasac.yaml`
  默认 True。经复核后采用 `False/False`（详细来源、冲突与更正见
  `hyperparameter_audit.md` §2.4–2.5、`failures.md` F-AUDIT-TABLE4）。
- 配置生成脚本：`scripts/make_configs.py`；完整有效配置：
  `configs/{mappo,happo,hasac}_seed1.json`（每次运行还会由 HARL 写入运行目录
  `config.json`，并记录 SHA256）。MAPPO/HAPPO 配置与 issue #26 JSON 逐项一致，
  仅 `seed=1`（任务要求）与 `torch_threads=2`（性能适配）不同；HASAC 按 Table 18 +
  Table 4 + 域表/tuned_configs 生成（`policy_freq` 用 runner 默认 1）。
- 代码差异：唯一相对 `ec8eb04` 的算法文件改动是
  `harl/models/base/act.py` 的 MultiDiscrete 熵广播最小修复（`F-GPU-MEM-BUG`，
  见 `failures.md`）。在 `entropy_coef=0` 下 1-iteration 更新后参数与修复前
  bitwise identical，只消除 ~15 GB 显存与无效计算；不影响算法数学。
- 性能相关设置：`device.cuda=true`、`torch_threads=2`（官方 issue #26 为 4；本机
  16 核下训练仅占每迭代 ~1–2% 时间，设 2 降低与 env workers 的线程竞争，
  记录为性能适配 D/E）、`OMP/MKL/OPENBLAS_NUM_THREADS=1`。

## 5. 随机种子与评估口径

- `set_seed(1)`：Python random、NumPy、PYTHONHASHSEED、PyTorch CPU/CUDA RNG。
- `LAGEnv.seed()` 为空实现（F-LAG-SEED），但 2v2 环境 reset 固定、pursue baseline
  确定性，因此环境轨迹不依赖 env RNG；训练随机性来自策略采样与网络初始化。
- MAPPO / HAPPO：
  - 每次迭代 rollout：20 threads × episode_length 1000 = 20,000 env steps；
  - 10M 共 500 iterations（实际训练 env steps = 10,000,000）；
  - 每 25 iterations（500,000 env steps）评估一次：20 episodes，10 eval threads；
  - 确定性策略；log_interval=5。
- HASAC：
  - off-policy，每次 loop 20 env steps；warmup 10,000 env steps；
  - `num_env_steps=10,000,000` → 500,000 loops；`train_interval=50`、
    `update_per_train=1`；按 HARL `off_policy_base_runner.py` 实现
    `update_num = update_per_train × train_interval = 50`，即每 50 loops
    （1,000 个新 env steps）执行 50 次 `train()`（batch_size=1000），
    折合 500,000 次更新、约每 loop（20 env steps）1 次更新；这是官方实现语义，
    不得为省时间改动；
  - 每 10,000 loops 评估一次：`cur_step = 10,000 + 10,000 × 20` →
    200,000, 400,000, …, 10,010,000；(HARL 计步包含 10K warmup，因此最后评估点
    为 10.01M，训练循环本身 10.00M env steps；如实记录)；
  - 评估 40 episodes，20 eval threads；动作确定性。
- 评估环境 reset 固定且评估策略确定性 → 同一评估点 20/40 回合为同一轨迹重复，
  回合间方差为 0；不绘制跨 seed 阴影（论文阴影来自 ≥4 seeds，§H.3.1）。
- 指标口径：Episode Return 为 `progress.txt` 记录的评估回合平均回报（HASAC
  记录平均回报，不含长度）；x 轴为环境步数（M steps），到实际最后一步截止。
- 单 seed 仅作初步证据，不宣称跨 seed 统计显著性；区分“训练过程波动”（同一 run
  相邻 eval 点/训练曲线波动）与“跨 seed 方差”（未测量）。

## 6. 训练启动、监控与检查点

- 启动命令：`scripts/run_train.sh {mappo,happo,hasac}`（见 `commands.sh`）；每个
  run 使用独立 `logs/<algo>/`、`checkpoints/<algo>/`；`setsid/nohup` 脱离 SSH。
- 并行调度采用**方案 B（两两并行接力）**：Stage 1 同时运行 HASAC 与 MAPPO；
  MAPPO 正常退出（exit_code=0）后由 `scripts/stage2_stager.py` 自动启动 HAPPO，
  HASAC 全程持续运行（见 `hardware_benchmark.md` §3）。任一 run 异常退出时
  watchdog/heartbeat 立即被发现并保留现场。
- 记录启动时间、host、Python、config SHA256、git SHA、完整命令、日志目录。
- 监控：`scripts/monitor_training.py` 每 30 s 读取 `progress.txt` / `profile.jsonl`，
  更新 `progress.md`、`logs/throughput_<algo>.csv`、`logs/system_monitor.csv`，
  并在每个新 eval 点将 `models/*.pt` 复制到 `checkpoints/<algo>/step_<step>/`
  （含 actor/critic/value_normalizer）。
- **续训限制**：HARL `save()` 只保存 actor/critic/value_normalizer 权重，不保存
  optimizer、value normalizer 优化器（无）、HASAC replay buffer、alpha/alpha
  optimizer 对象、RNG 状态、当前步数/迭代与 LR schedule 状态；`restore()` 只加载
  权重、不恢复训练循环步数。因此本仓库无法无损严格续训；检查点用于分析/评估
  或近似 warm-start（不用于冒充连续训练）。不将仅保存权重称为 lossless resume。
- 异常处理：进程退出码写入 `logs/<algo>/exit_code`；保留 stdout/profile；定位后
  最小修复并记录到 `failures.md`；若恢复训练则记录为同 seed 重启（不静默拼接）。

## 7. 数据、图表与结果口径

- 数据导出来源：各 run 的真实 `progress.txt`（评估点）与 `profile.jsonl`（耗时）；
  不使用论文图片估读数值，不插值、不填充未完成区间、不伪造数据。
- 数据文件：`data/{mappo,happo,hasac}_seed1.csv`（列：algo, seed, step, eval_return,
  wall_time_s 等），`data/summary.csv`。
- 图表（`scripts/plot_results.py`）：
  - 01/02 复现主图（三曲线同图；x=M steps；MAPPO 绿、HAPPO 蓝、HASAC 紫；
    seed=1；同平滑方法/窗口）；
  - 03 raw 曲线；04 smoothed 曲线（相同平滑参数，记录在脚本与报告）；
  - 05 训练进度；06 吞吐；07 最终回报；若实际步数不同则 08 等步数比较（公共区间）；
  - ≥300 DPI PNG + PDF；单 seed 无跨 seed 阴影；曲线止于实际最后步。
- 结果指标（`data/summary.csv` 与 `reproduction_results.md`）：
  实际 env steps、实际耗时、平均 steps/s、最终 eval 回报、尾部（如最后 3 个 eval 点）
  均值/标准差、公共训练区间 AUC、相邻 eval 波动指标、异常/中断记录。
- 完成状态：`completed_10M` / `partial_<steps>` / `failed`，如实标注，不把 partial
  标为 full reproduction；若任一未到 10M，使用公共覆盖区间做等步数比较。
