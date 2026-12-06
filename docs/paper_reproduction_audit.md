# LAG 论文复现审计

日期：2026-12-06
审计对象：
- 论文：*Light Aircraft Game: Basic Implementation and training results analysis*，arXiv:2506.14164v1（2025-06-17，7 页）
- 论文官方代码：<https://github.com/xiaxiaoguang/LightAircraftGame>（论文首页超链接）
- 上游算法框架：<https://github.com/PKU-MARL/HARL>（commit `099d29e729a0d5796e141aaac2e862bd25ae0db7`，2026-11-14）

本文件只记录**可从论文、论文官方仓库、上游 HARL 代码直接核实的事实**，以及显式标注的推断。
不把论文 Table 1 的数字当作我们自己跑出的结果。

---

## 1. 论文本身的事实

| 项目 | 事实 |
|---|---|
| 标题 | Light Aircraft Game: Basic Implementation and training results analysis |
| 版本 | arXiv:2506.14164v1，2025-06-17 |
| 篇幅 | 7 页；使用 ICML 2022 模板 |
| 实验章节 | **正文第 4 节“Experiments”为空**，没有训练细节、超参数、硬件或随机种子说明 |
| 报告的结果 | 仅 Table 1（5 个任务 × 2 个算法 × 3 个训练节点），以及第 5 节的定性分析 |
| 官方代码声明 | 论文首页 “Our Github Repo” 指向 `xiaxiaoguang/LightAircraftGame`，README 写明 “Just improve the LAG part of HARL”，即 HARL 的 LAG 定制分支 |
| 官方仓库内容 | 含 `harl/` 代码、`train.sh`/`train2.sh`、`tuned_configs/`、`results/`（10 组实验的 config、progress、TensorBoard、模型） |

**结论**：论文正文无法独立支撑复现；真正的复现依据是论文官方仓库中的
`results/**/config.json` 与 `progress.txt`。本审计以这些工件为准。

**环境保真度旁证（本项目实测）**：把论文作者保存的 6 个 checkpoint
（HAPPO/HASAC × 2-agent/4-agent × 层次化/非层次化 × NoWeapon/Shoot）加载到
本仓库移植的环境中，按论文评估协议复算，6 个结果与论文 `progress.txt` 的
对应值在双精度下一致（最大差 1.25e-11）。详见 `docs/reproduction_results.md` §0。

---

## 2. 复现范围与任务语义

论文 Table 1 覆盖 2v2 场景下的 5 个任务：

| # | 列名（论文） | HARL 任务路径 | 受 RL 控制的飞机 | 对手 |
|---|---|---|---|---|
| 1 | NoWeapon HierarchySelfplay | `2v2/NoWeapon/HierarchySelfplay` | 4（红 2 + 蓝 2） | 同策略自博弈 |
| 2 | NoWeapon SelfPlay | `2v2/NoWeapon/Selfplay` | 4（红 2 + 蓝 2） | 同策略自博弈（低层直接控制） |
| 3 | NoWeapon vsBaseline | `2v2/NoWeapon/vsBaseline` | 2（红方） | 蓝方 `pursue` 规则 baseline |
| 4 | ShootMissile HierarchySelfplay | `2v2/ShootMissile/HierarchySelfplay` | 4（红 2 + 蓝 2） | 同策略自博弈 |
| 5 | ShootMissile HierarchyVsBaseline | `2v2/ShootMissile/HierarchyVsBaseline` | 2（红方） | 蓝方 `maneuver` 规则 baseline |

依据：
- `harl/envs/lag/JSBSim/configs/2v2/**/*.yaml` 中的 `task` 字段与 `use_baseline`/`baseline_type`；
- `xiaxiaoguang/LightAircraftGame` 版的 `MultipleCombatTask.num_agents` 返回 **4**，
  `MultipleCombatVsBaselineTask.num_agents` 统计 `aircraft_configs` 中以 `A` 开头的键，返回 **2**；
- `MultipleCombatEnv.step` 对所有 `agents` 调用 `normalize_action`；vsBaseline 时蓝方动作由
  `baseline_agent.get_action(...)` 生成，自博弈时 4 架飞机均由策略控制；
- 论文官方仓库 `results/` 的自博弈实验模型含 `actor_agent0..3.pt`，vsBaseline 实验含 `actor_agent0/1.pt`。

> **重要差异（上游 HARL vs 论文仓库）**：PKU-MARL/HARL `main`（2023-06-14 的
> “merge HASAC into HARL”）把 `MultipleCombatTask.num_agents` 改成 2，并修改了观测/共享观测
> 维度与 baseline 分支。按该版本运行 `2v2/NoWeapon/HierarchySelfplay` 时，`_unpack` 只为
> 2 个 agent 解包动作，而 `step()` 遍历全部 4 架飞机，蓝方 `action=None` 会直接触发
> `TypeError: 'NoneType' object is not subscriptable`。本复现因此以**论文官方仓库的 LAG 实现**
> 为准（4-agent 自博弈），而不是上游 HARL main 的 2-agent 协作改版。详见
> `docs/codebase_audit.md`。

---

## 3. 训练预算与配置（来自论文官方仓库）

`results/**/config.json` 是论文实际运行配置的落盘快照。关键参数：

### 3.1 HAPPO

| 参数 | 值 |
|---|---|
| `n_rollout_threads` | 12 |
| `num_env_steps` | 1,500,000（全部 5 个任务） |
| `episode_length` | 100 |
| `eval_interval` | 25 次迭代 = 25 × 100 × 12 = **30,000 env steps** |
| `n_eval_rollout_threads` / `eval_episodes` | 10 / 20 |
| `torch_threads` | 4 |
| actor lr / critic lr | 1e-3 / 5e-4 |
| hidden sizes | [128, 128] |
| seed | 1 |
| 其余 | HARL `happo.yaml` 的官方默认值（ppo_epoch=5, clip=0.2, gamma=0.99, gae=0.95, ValueNorm=True 等） |

### 3.2 HASAC

| 参数 | 值 |
|---|---|
| `n_rollout_threads` | 12 |
| `num_env_steps` | 700,000（NoWeapon HierarchySelfplay / Selfplay、Shoot HierarchySelfplay）；2,000,000（两个 vsBaseline 任务） |
| `warmup_steps` | 10,000 |
| `eval_interval`（迭代） | 10,000；对应 `cur_step = warmup + step × 12` → 每 **120,000 env steps** 评估一次 |
| `n_eval_rollout_threads` / `eval_episodes` | 20 / 40 |
| `torch_threads` | 4 |
| actor lr / critic lr | 1e-3 / 5e-4 |
| hidden sizes | [256, 128] |
| `train_interval` / `update_per_train` | 50 / 1 |
| seed | 1 |

**口径说明**：
- HAPPO 的 `total_num_steps = episode × episode_length × n_rollout_threads`；
  评估记录步数等于该值（30K 的整数倍）。
- HASAC 的评估记录步数 = `warmup_steps + step × n_rollout_threads`；
  因此评估点从 130,000 开始，之后每 120,000 递增。
- Table 1 的 130K / 370K / 610K 分别对应 HASAC 的第 1 / 3 / 5 次评估。

---

## 4. Table 1 数值的逐项核对（FACT）

将论文 Table 1 与论文仓库 `progress.txt` 的对应行比较，**全部 30 个数字逐项一致**
（论文保留两位小数）：

### HAPPO

| Env timestep | NoWeapon HierarchySelfplay | NoWeapon SelfPlay | NoWeapon vsBaseline | Shoot HierarchySelfplay | Shoot HierarchyVsBaseline |
|---|---:|---:|---:|---:|---:|
| 510K | -54.13（-54.129344） | -13.81（-13.813076） | -109.71（-109.708623） | 385.27（385.270388） | 13.52（13.515038） |
| 1.02M | -37.56（-37.557875） | -41.23（-41.230815） | -95.81（-95.814370） | 910.50（910.500703） | 25.07（25.072221） |
| 1.5M | 31.61（31.612176） | -66.92（-66.924946） | -96.68（-96.680773） | 782.46（782.458948） | 1090.17（1090.172187） |

### HASAC

| Env timestep | NoWeapon HierarchySelfplay | NoWeapon SelfPlay | NoWeapon vsBaseline | Shoot HierarchySelfplay | Shoot HierarchyVsBaseline |
|---|---:|---:|---:|---:|---:|
| 130K | 30.14（30.138341） | -24.88（-24.884612） | 31.53（31.525582） | -6.79（-6.789384） | 4.77（4.770566） |
| 370K | 30.25（30.249927） | -31.12（-31.122979） | 30.68（30.679434） | 735.59（735.585686） | 203.80（203.801237） |
| 610K | 30.20（30.196515） | 7.82（7.819062） | 29.38（29.377414） | 918.70（918.704210） | 468.34（468.339874） |

（括号内为 `progress.txt` 原始数值。）

### 4.1 评估奖励的真实口径（**关键发现**）

`progress.txt` 每行是
`env_timestep, eval_average_episode_reward[, eval_average_episode_length]`。
HAPPO 的行只有两列（该分支的 logger 不记录平均回合长度）；HASAC 的行有三列。

进一步追踪 `harl/common/base_logger.py::eval_log` 与
`harl/common/base_logger.py::eval_thread_done`：

```python
# per thread, at episode end:
self.eval_episode_rewards[tid].append(np.sum(self.one_episode_rewards[tid], axis=0))
# at eval end:
self.eval_episode_rewards = np.concatenate([...])   # shape: (episodes * n_agents, 1)
eval_avg_rew = np.mean(self.eval_episode_rewards)
```

`np.sum(one_episode_rewards, axis=0)` 作用于形状 `(steps, n_agents, 1)` 的逐步奖励，
结果是**每个 agent 各自的回合总回报**（不是标量回合奖励）。因此：

- `eval_average_episode_reward` = 对所有**回合 × agent** 的回报取均值；
- 由于 LAG 在 `MultipleCombatEnv.step` 内对同队奖励取平均，
  自博弈任务的 4 个 agent 得到两组值：红队团队回报、蓝队团队回报；
- **自博弈任务的评估值 = (红队回报 + 蓝队回报) / 2**，
  `eval_max_episode_reward` = 两队中较好的那一队；
- **vsBaseline 任务只有 2 个受控 agent（都是红方）**，
  评估值 = 红队回报，`eval_max == eval_average`。

证据（论文官方 TensorBoard，HAPPO）：

| 任务 | 受控 agent | 30K avg | 30K max | 关系 |
|---|---:|---:|---:|---|
| NoWeapon vsBaseline | 2（红） | -106.49 | -106.49 | 相等 |
| Shoot HierarchyVsBaseline | 2（红） | -27.72 | -27.72 | 相等 |
| NoWeapon HierarchySelfplay | 4（红蓝） | -19.17 | +13.83 | avg=(红+蓝)/2 |
| NoWeapon Selfplay | 4（红蓝） | -18.46 | -16.00 | 不等 |

**另一个事实**：在**本复现的 `MultipleCombatEnv`（2v2）**中，reset 初始条件、
规则 baseline、评估策略（确定性 argmax）都不含随机性；因此在 vsBaseline 任务中
`eval_max == eval_average` 说明 20 个评估回合是**同一条确定性轨迹的重复**。
`eval_episodes=20/40` 并不提供随机性意义上的方差缩减；它只是把同一条轨迹
重复采样。**单 seed 的训练结果，其评估值没有“回合级”误差棒，只有训练轨迹
之间的方差。**

**范围限定**：`SingleCombatEnv` 用 `np_random.shuffle` 打乱初始状态，
`SingleControlEnv` 用 `np_random.uniform` 采样初始朝向/高度/速度；
“LAG reset 无随机性”只对 `MultipleCombatEnv` 成立，不能外推到其他 scenario。

**直接验证（本仓库）**：把同一个 30K checkpoint 分别用 eval env seed=1 与
seed=2 评估（其余配置不变），两次结果都是
**-52.0019094618266**。需要注意：`LAGEnv.seed` 是空实现（`pass`），
`make_eval_env` 传入的 seed 被丢弃，因此该测试证明的是“config/seed 路径
不改变结果”，确定性本身由 `MultipleCombatEnv` 不使用 `np_random` 保证。
它支持：
- 评估环境没有随机性来源；
- 论文 Table 1 的数值是**一条确定性评估轨迹**的结果，而不是多回合统计量。

对 4-agent 自博弈任务，“回合相同”是由代码语义与 avg/max 的精确复现推断的，
没有逐 agent/逐回合的原始日志。

**对复现的含义**：
1. 自博弈任务的 Table 1 数值**不是红队性能**，而是红蓝两队回报的平均；
   解释 HAPPO 在 NoWeapon 自博弈上的负值时必须考虑这一点。
2. 任何跨任务比较都必须先确认受控 agent 数（4 vs 2）。
3. 我们的复现必须使用同一 logger 口径（本项目即上游 HARL logger，未改）。

### 4.2 自博弈评估值的“隐藏不对称”（FACT + 推断）

由 `avg = (red + blue)/2` 与 `max = max(red, blue)` 可反推另一队：
`other = 2·avg − max`。论文 HAPPO 官方日志给出的反推值：

| 任务 | step | 报告 avg | 较好一队 (max) | 反推较差一队 |
|---|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | 510K | -54.13 | +31.78 | **-140.04** |
| NoWeapon HierarchySelfplay | 1.02M | -37.56 | +31.78 | **-106.90** |
| NoWeapon HierarchySelfplay | 1.5M | 31.61 | +32.72 | 30.50 |
| NoWeapon Selfplay | 510K | -13.81 | -5.86 | -21.76 |
| NoWeapon Selfplay | 1.02M | -41.23 | +8.70 | **-91.17** |
| NoWeapon Selfplay | 1.5M | -66.92 | +3.87 | **-137.72** |
| ShootMissile HierarchySelfplay | 510K | 385.27 | +643.43 | +127.11 |
| ShootMissile HierarchySelfplay | 1.02M | 910.50 | **+1852.17** | **-31.17** |
| ShootMissile HierarchySelfplay | 1.5M | 782.46 | **+1594.89** | **-29.97** |

**OBSERVATION**：论文 Table 1 的 910.50 / 782.46 等“高分”是
（强队 + 弱队）/2；其中一队实际上接近 0 或为负。自博弈训练出现
**队伍间能力严重不对称**，报告的平均值会掩盖这一点。

**LIMITATION/注意**：
- 我们不知道 max 对应红队还是蓝队，因此反推值只能作为“较好/较差队”的界；
- 论文 HASAC 的日志只记录 `eval_average_episode_rewards` 与
  `eval_average_episode_length`，**没有 eval_max**，无法做同样的反推；
- 该不对称性在解释“HAPPO 是否学会协作”时非常关键：平均值高不等于
  “两个 agent/两支队伍都强”。这一点直接影响方向 C（credit assignment）
  与后续评估协议设计（建议同时报告红/蓝队回报）。

---

## 5. 论文未公开、必须推断或自行选择的信息

| 缺失项 | 状态 | 本项目的处理 |
|---|---|---|
| 随机种子数量 | 论文只落盘 seed=1 的单次运行 | 主复现用 seed=1；若时间允许补 seed=2/3，并明确标注为“补充种子” |
| 训练硬件与耗时 | 论文未写；仓库仅能从未被修改的 TensorBoard `wall_time` 反推 | 在 `docs/hardware_benchmark.md` 报告论文工件反推值与本机实测值，分开标注 |
| 评估奖励的精确定义 | 论文正文未定义 | 采用代码事实：`eval()` 中 `eval_avg_rew = mean(episode_rewards)` |
| 方差/置信区间 | 论文未报告 | 单种子结果只描述趋势，不声称统计显著性 |
| 超参数表 | 论文无 | 以官方仓库 `config.json` 为唯一可追溯来源 |
| “Experiments”节 | 正文为空 | 本审计明确指出这是论文缺陷，不臆造内容 |
| 训练中是否包含 warmup | HAPPO 无显式 warmup；HASAC 有 10K warmup | 按代码口径记录 |

---

## 6. 复现基线与偏差声明

1. **算法代码**：以上游 HARL `main` 为准；仅在 LAG 环境层移植论文官方仓库的
   `multiplecombat_task.py`（唯一实质差异；`env_base.py` / `multiplecombat_env.py`
   经核对仅多/少空行，语义相同，未保留），并修复 numpy 2 兼容问题
   （`np.int` → `np.int32`）。所有改动见 `docs/codebase_audit.md` 与 git 历史。
2. **超参数与预算**：直接使用论文官方 `config.json`（10 份副本存于
   `experiments/2026-12-06/configs/paper/`，附 SHA256）。
3. **已声明的偏差**：
   - HASAC 两个 vsBaseline 任务的官方 config 为 2M 步，但 Table 1 只报告到 610K；
     本轮将这两个任务**冻结为 700K**（覆盖 Table 1 的 610K 节点），并在结果文档中
     逐实验标注实际步数。这是**预算截断**，不是算法或配置改动。
   - 本机 Python 3.12 / torch 2.8 / JSBSim 1.1.6，与论文作者环境（未知）可能存在
     数值差异；该差异只在 `LIMITATION` 中报告，不用于解释结果好坏。
4. **禁止事项**：不修改奖励、终止条件、动作空间、网络结构、更新顺序或评估回合数
   来“对齐”论文数字；不以少跑步数冒充完成预算。

---

## 7. 论文仓库产物清单（作为对照基准）

`xiaxiaoguang/LightAircraftGame/results/` 含：

- 10 组主实验（HASAC Shoot HierarchyVsBaseline 有两条重复运行记录，配置相同）；
- 每组：`config.json`、`progress.txt`、`trainloss.txt`（仅 HAPPO）、
  `logs/events.out.tfevents.*`、`summary.json`、`models/*.pt`；
- HAPPO 5 组均有 4 个（自博弈）或 2 个（vsBaseline）actor checkpoint；
- HASAC 5 组均有 actor、critic、target critic、value normalizer checkpoint。

这些产物只用于**对照与离线验证**，不作为本项目的训练结果；本项目所有结果必须由
我们自己的训练产生，并记录 Git commit、配置 SHA256 与种子。
