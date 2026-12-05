# LAG 论文复现实验协议（2026-12-06 campaign）

本协议在启动正式训练**之前**冻结。任何与本文档不一致的操作必须在
`docs/reproduction_results.md` 中逐项记录，不得静默修改。

---

## 1. 目标与成功判据

**目标**：用官方 HARL 算法代码 + 论文官方 LAG 环境语义，独立训练 HAPPO/HASAC
× 5 个 2v2 任务，在论文 Table 1 的三个节点上产出可对照的
`eval_average_episode_reward`，并给出真实 wall-clock 成本模型。

**成功判据（按优先级）**：

1. 10 组实验各有一次完整、可追溯（config SHA256 + git SHA + seed）的运行记录；
2. 论文节点上存在评估记录，且评估协议与论文一致（HAPPO 每 30K 步 × 20 回合；
   HASAC 每 120K 步 × 40 回合）；
3. 结果文档明确区分 FACT / OBSERVATION / HYPOTHESIS / LIMITATION；
4. 给出 HAPPO 与 HASAC 的实测每轮/每步成本，以及并行调度收益；
5. 不以截断预算冒充完成；未完成的以实际步数与 ETA 记录。

**非目标**：不在本轮修改奖励/网络/更新顺序；不把自建 N-v-N 或 MAPPO 结果混入
论文对照表。

---

## 2. 实验矩阵（10 组，seed=1）

| exp_id | algo | task | 配置预算 | 论文 Table 节点 |
|---|---|---|---|---|
| `happo_nw_hself` | HAPPO | 2v2/NoWeapon/HierarchySelfplay | 1.5M | 510K / 1.02M / 1.5M |
| `happo_nw_self` | HAPPO | 2v2/NoWeapon/Selfplay | 1.5M | 同上 |
| `happo_nw_vsbase` | HAPPO | 2v2/NoWeapon/vsBaseline | 1.5M | 同上 |
| `happo_sm_hself` | HAPPO | 2v2/ShootMissile/HierarchySelfplay | 1.5M | 同上 |
| `happo_sm_hvsbase` | HAPPO | 2v2/ShootMissile/HierarchyVsBaseline | 1.5M | 同上 |
| `hasac_nw_hself` | HASAC | 2v2/NoWeapon/HierarchySelfplay | 700K | 130K / 370K / 610K |
| `hasac_nw_self` | HASAC | 2v2/NoWeapon/Selfplay | 700K | 同上 |
| `hasac_nw_vsbase` | HASAC | 2v2/NoWeapon/vsBaseline | 700K¹ | 同上 |
| `hasac_sm_hself` | HASAC | 2v2/ShootMissile/HierarchySelfplay | 700K | 同上 |
| `hasac_sm_hvsbase` | HASAC | 2v2/ShootMissile/HierarchyVsBaseline | 700K¹ | 同上 |

¹ 论文官方 config 对两个 HASAC vsBaseline 任务设为 2,000,000 步，但 Table 1 只报告
到 610K。本轮的**首要目标是对齐 Table 1 节点**，因此这两个任务的预算**已冻结为
700K**（评估点覆盖 130K/370K/490K/610K），并在
`docs/reproduction_results.md` 的 `DEVIATIONS` 中明确记录为“预算截断，非算法改动”。
如后续时间允许，再补跑 2M 版本并另行标注。

配置来源：`experiments/2026-12-06/configs/paper/*.json`，
逐份从 `xiaxiaoguang/LightAircraftGame/results/**/config.json` 复制；
SHA256 见 `manifests/experiments.csv`。启动时通过 HARL `--load_config` 加载，
仅用 CLI 覆盖 `exp_name`、`log_dir`、`n_rollout_threads`（保持 12）与
`torch_threads`（并发时用 2；论文为 4）。

---

## 3. 评估协议

| 项 | HAPPO | HASAC |
|---|---|---|
| 评估频率 | 每 25 次迭代 = 30,000 env steps | 每 10,000 次迭代，`cur_step = 10000 + step×12` = 120,000 间隔 |
| 并行评估环境 | 10 | 20 |
| 每轮评估回合数 | 20 | 40 |
| 动作选择 | 确定性（`deterministic=True`） | 确定性（`stochastic=False`） |
| 指标 | 所有**回合 × agent** 的回合总回报均值 | 同左 |
| 记录文件 | `progress.txt`（step,reward） | `progress.txt`（step,reward,avg_len） |

**指标口径（重要）**：`eval_log` 对每个 agent 的回合总回报取均值；
同队奖励在环境内已平均。因此 4-agent 自博弈任务的值 =（红队回报+蓝队回报）/2，
2-agent vsBaseline 任务的值 = 红队回报。评估策略为确定性 argmax，
LAG 的 reset 无随机性 → 20/40 个评估回合是同一条轨迹的重复，
评估值没有回合级误差棒。详见 `docs/paper_reproduction_audit.md` §4.1。

评估环境种子由 HARL `make_eval_env(seed=algo seed)` 生成：
`seed*50000 + rank*10000`。保持与论文相同的 `n_eval_rollout_threads`
（10/20）与 `eval_episodes`（20/40），避免改变评估回合集合。

论文节点对应的评估行：
- HAPPO：`progress.txt` 中 step ∈ {510000, 1020000, 1500000}；
- HASAC：step ∈ {130000, 370000, 610000}。

若某节点因终止条件/日志粒度不存在，报告**最近的相邻评估点**并注明偏差步数，
不做插值、不重训“凑点”。

---

## 4. 训练与资源调度

- 每条泳道一个独立训练进程，`CUDA_VISIBLE_DEVICES` 绑定单卡；
- `n_rollout_threads = 12`（与论文配置一致，不因并发修改）；
- `torch_threads = 2`（仅影响 CPU 线程数，不改变算法；论文为 4）；
- env worker 内 `torch.set_num_threads(1)`（性能补丁，见 `codebase_audit.md`）；
- 4 条泳道（12 worker/条 = 48，匹配 cgroup 48 核配额）；调度计划见
  `configs/campaign_plan.json`；
- 每个实验独立日志目录 `runs/<exp_id>/`，含 `launch.log`、`stdout.log`、
  `profile.jsonl`、`results/`；
- 禁止同时启动同一 exp_id 的两个副本；禁止修改正在运行实验的配置。

**时间纪律**：T+9.5h 停止启动新实验；T+9.75h 对仍在训练的实验做安全中断检查
（checkpoint 已在每次 eval 保存），整理结果并提交。

---

## 5. 冒烟测试（Smoke Test）验收

在正式实验前，HAPPO 与 HASAC 各完成一次最小化端到端测试，必须验证：

| 检查项 | HAPPO smoke | HASAC smoke |
|---|---|---|
| 环境 reset / step | ✅ | ✅ |
| obs / share_obs 维度 | ✅ (4×27 / 4×108) | ✅ (4×27 / 4×108) |
| action 维度 | ✅ MultiDiscrete[3,5,3] | ✅ 同左 |
| reward / done 无 NaN | ✅ | ✅ |
| actor & critic 正常更新 | ✅ 4 actor + 1 critic | ✅ 4 actor + twin critic |
| 评估执行 | ✅ 10 次 | ✅ 1 次（收尾中） |
| checkpoint 保存 | ✅ 6 个 .pt | ✅ 9 个 .pt |
| `progress.txt` 生成 | ✅ | ✅ |
| profile.jsonl 分段耗时 | ✅ | ✅ |

已知非论文配置的 smoke 现象（不作为结果）：
- HASAC 若 warmup 经验不足 `batch_size`，`OffPolicyBufferEP.sample()` 会越界
  （`IndexError`）；正式配置 warmup=10,000 ≥ batch=1,000，不触发。该现象记录为
  `LIMITATION`（代码对极小 warmup 不鲁棒），正式实验仍用论文配置。

---

## 6. 记录与归档

每个实验必须落盘：

1. `config.json`（运行目录内，HARL 自动保存）与启动 CLI；
2. `progress.txt`（评估曲线）；
3. `logs/` TensorBoard（actor/critic loss、entropy、grad norm、importance weights）；
4. `profile.jsonl`（分段 wall-clock）；
5. `stdout.log`（FPS 与异常）；
6. `launch.log`（git SHA、config SHA256、GPU、线程数、起止时间）；
7. 最终 `models/*.pt`（服务器保留；小体积最终权重可按需归档）。

**进 Git**：配置、manifest、progress、profile、summary、报告、图表、关键 CSV。
**不进 Git**：完整 `runs/` 目录、逐 checkpoint 大文件、临时文件、凭据。
归档脚本与 SHA256 清单在 campaign 结束后生成。

---

## 7. 偏差与失败处理

- 训练崩溃：保留日志，记录 failure ID（沿用 SEU-SRTP 的分类风格），修复后
  从最近 checkpoint 恢复；若无法恢复，重跑并从 manifest 标记。
- 时间不足：按优先级保留 HAPPO 5 组 + HASAC 5 组的第一条曲线；优先保证
  **覆盖 10 组**，其次保证论文节点完整，最后才考虑加种子。
- 绝不为对齐节点修改 `episode_length`、`n_rollout_threads`、评估回合数或奖励。
- 所有偏差写入 `docs/reproduction_results.md` 的 `DEVIATIONS` 小节。
