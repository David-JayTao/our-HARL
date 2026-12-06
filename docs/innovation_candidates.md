# 创新方向候选与验证计划

日期：2026-12-06
前置约束：先完成基础复现；创新实验与论文复现严格分离（不同 exp_id 前缀、
不同目录、不同对照表）。单种子结果只作为趋势，不声称显著性。

本文件记录**技术问题、可检验假设、最小实验设计与预计成本**，并明确哪些断言
尚未被证据支持。所有成本按 `docs/hardware_benchmark.md` 的实测模型估算。

---

## 方向 A：Critic 稳定性改进

### A.0 前提核查（已完成一部分）

论文第 5.4 节声称：HAPPO 的 critic loss 曲线“极其崎岖”，且 critic 的不规则
行为在时间上与评估奖励的大幅下跌重合，暗示因果关系。

我们从论文官方仓库的 TensorBoard 日志中提取了 5 个 HAPPO 任务的
`critic/value_loss`、`critic/critic_grad_norm`、`agent_0/*` 与评估曲线
（脚本 `experiments/2026-12-06/scripts/analyze_paper_stability.py`，
结果在 `experiments/2026-12-06/analysis/paper_stability/`）。

**FACT**：
- `value_loss` 的 spike ratio（最大一阶差分 / 中位数绝对值）为
  **21–109×**；`critic_grad_norm` 最大 1.8–7.9，spike ratio 5.9–19.7×。
- 评估奖励的最大单次跌幅：NoWeapon 三个任务 −81.5/−102/−121；
  Shoot 两个任务 −705/−803。
- 但将每个评估节点前 30K 步内的 critic 波动与评估跌幅做 Spearman 相关，
  **critic 指标的相关性都很弱且方向不一致**：
  - 有符号跌幅 vs value-loss std：[-0.089, +0.138]；
  - 有符号跌幅 vs critic grad max：[-0.033, +0.136]；
  - |跌幅| vs value-loss std：[-0.447, +0.134]。
  （另有一组 actor grad 的 |跌幅| 相关性范围 [-0.578, +0.377]，但那是
  **actor** 指标，不能当作 critic 证据。）

**OBSERVATION**：论文的“critic 不稳定”在单指标意义上成立（loss 与 grad 的
相对波动很大），但“critic 波动与评估下跌在时间上重合”这一因果性断言，
用其自身日志的窗口相关分析**没有得到一致支持**。

**LIMITATION**：日志粒度（critic 每 5 次迭代、eval 每 25 次迭代）、窗口宽度、
以及相关性不等于因果，都会影响结论。需要在本项目的 HAPPO 运行中，用更细的
日志（每 5 次迭代）与多种滞后窗口重做，并检查具体下跌事件前后的 critic 值。

**进一步证据（评估口径）**：论文 HAPPO 的评估值在自博弈任务上是
（红队+蓝队）/2；例如 Shoot HierarchySelfplay 1.02M 的 910.50 实际由
+1852.17 与 -31.17 平均而来。因此“评估下跌”可能只是较弱一队的变化，
未必由 critic 引起。方向 A 的前提需要同时检查队伍拆分后的曲线
（本项目已有 `eval_team_split.py`）。

### A.1 候选干预（按成本从低到高）

| ID | 干预 | 理论动机 | 实现成本 | 验证成本 |
|---|---|---|---|---|
| A1 | Critic 梯度裁剪（独立于 actor） | 限制单次 value 更新幅度，降低 loss 尖峰 | 低（VCritic.train 中 clip） | 510K HAPPO ≈ 0.9h |
| A2 | `critic_epoch` 5 → 3/8 | 减少/增加 critic 对同一批数据的过拟合 | 极低（配置） | 0.9h/组 |
| A3 | `use_valuenorm` / `huber_delta` 消融 | ValueNorm 与 Huber 目标对异常回报的敏感性 | 极低（配置） | 0.9h/组 |
| A4 | Critic 学习率 5e-4 → 2.5e-4 / 1e-3 | 降低 value 更新的方差 | 极低（配置） | 0.9h/组 |

**推荐**：先做 A2/A3/A4 的配置级消融（不改代码、完全可复现），再决定是否
实现 A1。若 A1 有效，需要同时报告它与 actor 梯度裁剪的交互。

### A.2 最小实验设计

- 任务：`2v2/NoWeapon/Selfplay`（论文中 HAPPO 最终 −66.92，最不稳定）。
  原计划第二个任务 `HierarchySelfplay` 因时间窗口未运行，因此 A 的结论
  只覆盖 Selfplay。
- 所有对照配置的 `use_linear_lr_decay=false`，把预算从 1.5M 截到 510K
  不会改变学习率调度；510K 的 A 运行与 1.5M 基线的前 510K 可逐迭代对照。
- 算法：HAPPO；种子 1；预算 **510K**（与论文第一个节点对齐；
  约 0.9–1.0h/组）。
- 对照：本项目 seed1/seed2 的 510K 评估值（+5.16 / +6.95），来自我们
  自己的 campaign 曲线（同配置、同评估点），不使用论文数字作差。
- 指标：510K 评估奖励、最后 5 次评估的标准差、critic loss spike ratio、
  最大评估回撤。
- 判定：干预组在 Selfplay 上不劣于基线，且至少一个稳定性指标改善 ≥20%，
  才值得进入 1.5M 验证；原设计的第二个任务需后续补跑后才能做跨任务判定。

预计：3 个配置 × 2 任务 × 0.9h = **5.4h 单 lane**；5 泳道并行约 **1.2h**。

### A.3 510K 消融结果（NoWeapon Selfplay，HAPPO，seed1）

**执行说明**：四组干预均为 510K、seed1、12 rollout threads，配置只改一个
参数：`a2_critic_epoch3`（critic_epoch 5→3）、`a3_no_valuenorm`（关闭
ValueNorm）、`a3_huber_delta1`（Huber delta 10→1）、
`a4_critic_lr2.5e-4`（critic lr 5e-4→2.5e-4）。所有配置
`use_linear_lr_decay=false`，510K 截断不改变学习率调度，因此与 1.5M 基线
的前 510K 可逐迭代对照。

**种子噪声背景**：基线 seed1/seed2 在 510K 为 +5.16/+6.95，但同一曲线在
中间节点差 10–30 分（如 480K：−15.04/+12.10）。17 个评估节点的
|seed1−seed2| 均值为 **20.6**、最大 120（30K），其中 8 个节点 >10
（`analysis/ablation_seed_band.csv`）。因此 1.8 分不能当作置信区间；
单 seed 的消融差异只能作为趋势。

<!-- ABLATION_TABLE -->

---

## 方向 B：对手策略多样性

### B.0 技术问题

论文的 vsBaseline 任务使用**单一固定规则对手**：NoWeapon 用 `pursue`，
ShootMissile 用 `maneuver`。HAPPO 在 NoWeapon vsBaseline 上长期停留在 −96 左右，
而在 Shoot 上能到 1090。一个重要问题是：策略是否只是过拟合了单一对手？
固定 baseline 的评估无法回答泛化性。

### B.1 候选方案

- **B1 对手混合（Opponent Mix）**：每个 episode 开始时从
  `{pursue, maneuver}`（可加 `dodge` 等变体）中随机选择蓝方 baseline；
  训练分布改变，评估时分别对每种 baseline 各跑固定回合数。
- **B2 对手池（Opponent Pool）**：保存历史 actor checkpoint，按概率采样作为
  蓝方策略；实现成本高于 B1，且需要处理 checkpoint 加载与观测兼容。
- **B3 课程学习**：先固定弱对手，再逐步混合强对手；需要难度度量。

**推荐先做 B1**：实现只需在 vsBaseline task 的 `reset()` 中按 episode 随机
选择 `baseline_type`，不改观测/动作/奖励；评估协议可保持固定 baseline 分别报告。
这是“分布外泛化”检验，不需要复杂模块。

**实现状态（已完成）**：
- 新增 `harl/envs/lag/JSBSim/tasks/mixed_baseline_task.py`；
- `MultipleCombatEnv` 新增 `*_mix` task 分发；
- 配置：NoWeapon `baseline_pool=[pursue, maneuver]`，
  Shoot `baseline_pool=[maneuver, dodge, pursue]`；
- 已验证 4 个 episode 的 baseline 序列随机切换、obs/动作维度不变；
- `happo_nw_vsbase_mix` 1.5M 实验已与复现 campaign 并行运行（seed=1）。

**实现限制（重要，LIMITATION）**：LAG 环境没有 `np_random`
（`LAGEnv.seed` 是空实现），混合选择因此回退到全局 `np.random`。
`SubprocVecEnv` 在 Linux 上用 fork 创建 worker，父进程的 NumPy RNG 状态被
复制，若各 worker 的重置次数保持同步，它们可能抽到相同的 baseline。
因此实际训练时的**每批对手多样性低于“每 episode 独立抽样”的设计**；
该问题会削弱 B1 的干预强度，结果应视为该设计的下界/初步证据。
修复方式：在 task 内维护独立 RNG，并在 fork 后按 worker id reseed；
本轮窗口内未改，避免推翻已完成实验。

**初步证据（零样本对手偏移）**：

| 训练方式 | checkpoint | 对 pursue | 对 maneuver | 对 straight（held-out） |
|---|---|---:|---:|---:|
| 论文 HAPPO（pursue 训练） | 1.5M | -96.68 | -58.00 | -55.79 |
| 固定 pursue（本次） | 30K | -52.0019 | +17.9454 | +15.7169 |
| 固定 pursue（本次 seed1） | 1.5M | **+32.5482** | **-75.5939** | **-124.8675** |
| 固定 pursue（本次 seed2） | 1.5M | **+30.6786** | **-4.3344** | **-3.5662** |
| 混合 pursue+maneuver（本次 seed1） | 1.5M | +7.5260 | -48.9470 | **-65.0510** |

早期 checkpoint 没有明显特化；但训练到 1.5M 后，对训练对手 +32.55、
对未见对手 -75.59。**HYPOTHESIS**：固定 baseline 训练产生了对手特化。
在下结论前必须排除两个混淆：

1. **对手内在难度不同**：pursue 是主动追踪，maneuver 是固定 180° 航向的
   规则机动。需要控制实验：同一 checkpoint 在两个对手上的相对变化、
   论文 checkpoint 对 maneuver 的评估、以及 held-out `straight` 对手。
   （30K 近随机策略对 maneuver 反而更好，+17.9 vs -52.0，说明 maneuver
   并非对任意策略都更难；这是弱控制，不是证明。）
2. **评估是 in-distribution**：B1 的训练池包含 pursue 与 maneuver，
   在这两个对手上评估只能说明多任务鲁棒性，不是泛化。因此新增
   held-out `straight` 对手（训练池不含），并要求混合模型在它上面也不劣。

相应控制实验已完成：论文 checkpoint 对 maneuver/straight 分别为 -58.00/-55.79
（都优于对 pursue 的 -96.68），排除“held-out 对手固有更难”。

**初步结论（两 seed 固定模型 vs 单 seed 混合，OBSERVATION）**：

- 固定 pursue 模型 seed1：pursue +32.55，但 maneuver -75.59、straight -124.87，
  最差 -124.87；
- 固定 pursue 模型 seed2：pursue +30.68，maneuver -4.33、straight -3.57，
  最差 -4.33；
- 混合 [pursue, maneuver] 模型（seed1）：pursue +7.53（-25.0），
  maneuver -48.95（+26.6），straight -65.05（+59.8），最差 -65.05（+59.8）。

**修正（重要）**：两个 seed 的固定模型都表现出“对训练对手强”
（+32.55/+30.68），因此“对手特化”的方向在两 seed 上一致；但**跨对手
劣化的幅度从 -124.87 到 -4.33，种子间差 120 分**。混合模型的 worst-case
（-65.05）恰好落在固定模型两 seed 的区间内，**因此“B1 改善 worst-case
59.8 分”不能归因于 B1，可能只是种子方差**。单 seed 混合实验不足以下结论。
B1 目前**未被证实**；需要混合模型 seed2 或配对多种子设计。

**Shoot 任务的相反结果（FACT）**：在
`2v2/ShootMissile/HierarchyVsBaseline` 上重复同一协议：

| 模型 | maneuver（训练） | pursue（池外） | dodge（池外） | 最差 |
|---|---:|---:|---:|---:|
| 固定 maneuver | **1540.35** | **598.38** | **137.66** | **137.66** |
| 混合 maneuver+pursue+dodge | 975.29 | 21.64 | 95.01 | 21.64 |

混合训练在 Shoot 上**三个对手全部变差**（最差从 +137.7 降到 +21.6）。
结合 NoWeapon 的单 seed 改善（尚未证实），说明 B1 即便有效也**高度依赖
任务与对手池设计**，不能作为通用方法宣称。可能原因（HYPOTHESIS）：Shoot 的 1.5M 预算下
三对手混合显著增加了策略要覆盖的行为空间，导致欠拟合；而 NoWeapon 的
对手池仅 2 个且任务更简单。

**结论**：B1 在 NoWeapon 上的效果**未被证实**（混合模型 seed1 的
worst-case 落在固定模型两 seed 的方差范围内）；在 Shoot 上三个对手
全部变差，当前配方不建议继续。下一步优先级：**混合模型 seed2/seed3**
（判定 B1 是否超出种子噪声）→ 池组成/比例消融；Shoot 需先降池或加预算。

### B.2 最小实验设计

- 任务：`2v2/NoWeapon/vsBaseline` 与 `2v2/ShootMissile/HierarchyVsBaseline`。
- 算法：HAPPO；seed 1；预算 1.5M（与复现一致）。
- 对照：复现的固定 baseline 结果（同任务、同预算）。
- 评估：分别在 pursue / maneuver 两种固定 baseline 下各 20 回合，
  报告两种条件的均值与最差条件。
- 判定：混合训练在**至少一种**评估 baseline 上不劣，且在另一种上显著更好
  （例如 ≥20%），才说明泛化收益。

预计：2 任务 × 2.4h = 4.8h 单 lane；若只做 NoWeapon 则 2.4h。

---

## 方向 C：多智能体协作与 Credit Assignment

### C.0 观察

LAG 的 2v2 环境在 `MultipleCombatEnv.step` 中对同队奖励取平均：

```python
ego_reward = np.mean([rewards[ego_id] for ego_id in self.ego_ids])
for ego_id in self.ego_ids: rewards[ego_id] = [ego_reward]
```

因此红方两架飞机共享同一奖励，个体贡献被平均掩盖。HAPPO 的 sequential update
在理论上考虑了前序 agent 的策略变化，但 critic 仍是联合价值函数，无法直接
区分“队友的贡献”。

### C.1 可检验假设

- H1：自博弈任务中，两个同队 agent 的 entropy / grad norm / 行为分布会趋同，
  导致协作冗余（例如两机追同一目标）。
- H2：将团队奖励替换为“个体态势奖励 + 团队事件奖励”的混合，能提升
  协作效率或至少不劣化。

**已有证据**：
- 队伍拆分分析显示自博弈的两队能力可以严重不对称（论文 HAPPO
  Shoot 1.02M：+1852 与 -31；本项目早期 nw_self 90K：+16.6 与 -28.8）。
  共享团队奖励并不能保证两队均衡，也不能保证同队两机行为互补。
- 对 50 个评估点的完整统计（|强队 − 弱队|）：
  论文 nw_hself 均值 110.9、70% 评估点 >50；本次 166.1、90%。
  论文 nw_self 51.5、32%；本次 54.4、56%。
  论文 sm_hself 1069.4、96%；本次 1406.8、90%。
  **两边的自博弈评估值都严重掩盖队伍不对称**，方向 C 的问题定义成立。
- 本项目 HAPPO 的 `entropy_within_team_std` 为 0.23–0.43（同队两机的
  熵差异），但这只是诊断代理，不能直接证明行为冗余；需要动作分布/
  轨迹层面的分析。
- **seed2 复现了队伍不对称**（截至当前训练步数）：
  nw_self 的 seed2 31 个评估点平均队差 42.9（seed1 全曲线 54.4）；
  nw_hself 的 seed2 22 个评估点平均 161.1（seed1 166.1）。量级接近，
  说明这不是单 seed 的评估假象，但不足以证明行为冗余。
  机器可读数据：`analysis/team_split/team_split.csv`。

### C.2 最小实验

- 先做**离线分析**（零训练成本）：从复现的 HAPPO Selfplay 运行中提取
  agent0/agent2 的 entropy、policy loss、动作分布，量化同队差异。
- 若 H1 成立，再实现 C1（奖励分解）在 510K 预算下做 1 组对照。
  该改动触及奖励函数，必须作为创新实验单独标注，不能混入复现。

预计：离线分析 0.5h；若做训练，510K × 1 任务 ≈ 0.9h。

### C.3 动作层诊断（seed1，单回合 1000 步，OBSERVATION）

用 `collect_team_actions.py` 复用 HAPPO 的评估路径（动作确定性），记录
`happo_nw_hself` 1.5M checkpoint 在一个评估回合内 4 个 agent 的高层动作
（[delta_altitude 3, delta_heading 5, delta_velocity 3]），再用
`analyze_team_actions.py` 计算同队/跨队动作分布的差异。评估回报
-16.242948894886073 与训练期 1.5M 评估一致；seed2 720K 的队伍回报
（-93.5/-44.0 每机）也与该点 avg=-68.74 的拆分一致，说明走的是同一条评估路径。

| 指标 | 同队对 (0,1),(2,3) | 跨队对（4 对） |
|---|---:|---:|
| 动作边际 TV 距离（均值，越小越像） | **0.605** | 0.737 |
| 完全相同动作元组比例 | **6.7%** | 0.9% |
| 动作时间序列相关（均值） | 0.092 | -0.022 |

分对看：

| 对 | 队伍 | TV | 完全相同 | 时间相关 |
|---|---|---:|---:|---:|
| 0-1 | 红（强，+25.3/机） | 0.799 | 4.9% | 0.185 |
| 2-3 | 蓝（弱，-57.8/机） | **0.412** | **8.4%** | 0.000 |

seed2 的 720K checkpoint（另一条训练轨迹，队伍强弱恰好反转）复测：

| 对 | 队伍 | TV | 完全相同 | 时间相关 |
|---|---|---:|---:|---:|
| 0-1 | 红（弱，-93.5/机） | **0.462** | 2.0% | 0.147 |
| 2-3 | 蓝（强，-44.0/机） | 0.807 | 0.0% | -0.309 |

Shoot 任务（`happo_sm_hself` 1.5M，动作维度 [3,5,3,2]）再测一次：

| 对 | 队伍 | TV | 完全相同 | 时间相关 |
|---|---|---:|---:|---:|
| 0-1 | 红（强，+463.1/机） | 0.563 | 0.2% | 0.045 |
| 2-3 | 蓝（弱，+374.2/机） | **0.425** | 0.4% | -0.104 |

**OBSERVATION**：同队动作比跨队略更同质（seed1 NoWeapon：TV 0.605 vs 0.737；
seed2 NoWeapon：0.635 vs 0.704；Shoot：0.494 vs 0.532），但“完全相同元组”
与时间相关的方向在 seed2/Shoot 上不稳定。**跨三个设置最稳定的模式是
“弱队同队更同质”**：NoWeapon seed1 弱队（蓝）TV 0.412 < 强队（红）0.799；
NoWeapon seed2 弱队（红）0.462 < 强队（蓝）0.807；Shoot seed1 弱队（蓝）
0.425 < 强队（红）0.563。方向一致，但**不能区分“同质导致弱”与
“落后导致同质”**（例如弱队两机同时逃逸/追同一目标）。
**论文 checkpoint 对照（重要）**：用同一诊断跑论文作者的
`happo_nw_hself` 1.5M checkpoint（队伍 +32.7/+30.5，均衡）：

| 指标 | 同队对 | 跨队对 |
|---|---:|---:|
| 动作边际 TV 距离（均值） | **0.490** | 0.888 |
| 完全相同动作元组比例 | 0.4% | 0.7% |
| 动作时间序列相关（均值） | 0.182 | 0.027 |

其队伍回报（32.7/30.5 每机）与论文 `progress.txt` 的 avg/max 拆分一致。
论文 checkpoint 的两对同队 TV 都约 0.49（0–1：0.493；2–3：0.488），
说明**“同队动作同质”本身可以是均衡训练/协调的结果，而不是弱队的专属特征**。
我们三个设置里的“弱队更同质”是**本项目的训练轨迹现象**，不能外推为
普遍规律；它更适合作为“队伍失衡”的诊断线索，而不是因果解释。

**论文 Shoot checkpoint 对照（反向证据）**：论文 `happo_sm_hself` 1.5M
checkpoint（队伍 +1594.9/−30.0，极端不对称；该回合 250 步即结束）：

| 对 | 队伍 | TV | 完全相同 | 时间相关 |
|---|---|---:|---:|---:|
| 0-1 | 红（强，+1594.9/机） | **0.370** | 14.8% | 0.156 |
| 2-3 | 蓝（弱，-30.0/机） | 0.568 | 0.0% | 0.114 |

这里**强队反而更同质**，与本项目三个设置的方向相反。结合论文 NoWeapon
均衡 checkpoint 的两队均约 0.49，可见“同队同质”与队伍强弱的关系
**没有跨策略/跨任务的一致性**：它既可能是协调，也可能是某一方的行为坍缩。
因此方向 C 的“弱队更同质”只能作为**本项目训练轨迹的诊断线索**，
不能作为普遍规律或因果解释。

**LIMITATION**：每个设置只有 1 个 checkpoint、1 条确定性回合轨迹；
需要多 checkpoint、事件级（导弹、击杀）与反事实分析才能判断因果。

---

## 方向 D：层次化控制改进

### D.0 事实

层次化任务的高层动作是离散的
`[delta_altitude ∈ {+0.1,0,-0.1}, delta_heading ∈ {−30°,−15°,0,15°,30°},
delta_velocity ∈ {+0.05,0,−0.05}]`，低层策略是固定的 `baseline_model.pt`。
高层动作分辨率低，且低层策略不可微、不可调。

### D.1 候选

- D1：提高高层离散分辨率（如 heading 9 档），动作空间变大，样本效率可能下降。
- D2：高层输出连续增量 + 低层策略固定；需要改动作空间与网络头。
- D3：低层策略微调（与高层联合训练）；成本高、稳定性风险大。

**判断**：D1 实现成本低（改 `norm_delta_*` 与 `MultiDiscrete`），但会改变
动作空间与论文配置，必须作为独立创新；D2/D3 超出本轮时间窗口。
建议在完成 A/B 之后，若仍有时间，只做 D1 的 510K 对照。

---

## 优先级与时间预算

| 优先级 | 方向 | 理由 | 预计 |
|---|---|---|---|
| P0 | A0 前提核查（我们的 runs） | 零训练成本，决定 A 是否值得做 | 0.5h |
| P1 | A2/A3/A4 配置消融 | 不改代码、可复现、成本低 | 1.2h（5 lane） |
| P2 | B1 对手混合 | 有明确泛化问题、实现简单 | 2.4–4.8h |
| P3 | C 离线分析 | 零训练成本，可解释性强 | 0.5h |
| P4 | D1 高层分辨率 | 改动动作空间，风险较高 | 2.4h |

**纪律**：每个创新实验必须有明确的对照（同任务、同预算、同评估协议），
并在 `docs/reproduction_results.md` 之外单独记录；不得为了“有创新”而堆叠
未经验证的模块。专利方向暂不展开：当前没有识别出足够新颖且可实施的技术方案，
单纯复现/调参/换算法不构成发明。
