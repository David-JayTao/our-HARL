# 10 小时自主复现最终报告（HARL × LAG）

日期：2026-12-06
窗口：02:16–12:16 CST（硬截止）；本报告的最终版本在 11:00–11:45 定稿。
详细数据与证据见 `docs/reproduction_results.md`、`docs/hardware_benchmark.md`、
`docs/innovation_candidates.md`、`docs/failures.md` 以及 `experiments/2026-12-06/`。

---

## 0. 执行摘要

1. **平台建成**：以官方 HARL 为算法框架、论文官方 LAG 实现为环境，
   建立 5 泳道并行、可追溯（config SHA256 + git SHA + seed）的复现平台。
   5 泳道 HAPPO 聚合 1082 env-steps/s（单 lane 225 FPS）。
2. **环境/评估保真度逐位验证**：6 个论文 checkpoint 在本环境复算，
   与论文 `progress.txt` 最大绝对差 **1.25e-11**（非逐位相同，但远超
   “同量级”要求）。覆盖 HAPPO/HASAC、2/4 agent、层次化/非层次化、
   NoWeapon/Shoot。
3. **复现结果**：HASAC NoWeapon 三任务 610K 在 seed1 与论文差异 **+0.3～+1.7 分**（seed2 Selfplay +0.20 vs 论文 7.82，差 7.6）；
   Shoot 两任务偏低 15–30%。HAPPO 五任务差异较大（-364～+1242），
   且训练轨迹与论文单 seed 不同；这与论文自身的高振荡和跨软件栈 RNG
   分叉一致。
4. **重要评估口径发现**：论文的 eval reward 是“回合 × agent”的均值。
   自博弈 4-agent 任务 =（红队+蓝队）/2；vsBaseline 2-agent = 红队。
   评估回合是确定性重复，无回合级方差。论文 Table 1 的自博弈数值
   严重掩盖队伍不对称（如 1.02M 的 910.50 =（+1852.17 + −31.17）/2）。
5. **创新初步结果**：
   - 方向 A：独立复现了“critic 高波动”，但“critic 波动与评估下跌相关”
     在论文与本次数据中都未获支持（value-loss std 的 |ρ|≤0.14；
     critic grad max 最大 |ρ|=0.275，仍弱且方向不一致）。510K 消融中
     `critic_epoch=3`（−15.67）与 `Huber δ=1`（−5.62，稳定性改善但回报
     下降）均失败；关闭 ValueNorm 的稳定性效应两 seed 复现（Δeval std
     4.47/9.29 vs 基线 26.7/18.9），但最终回报 +7.53/−10.32，回报效应
     不可复现；**`critic lr=2.5e-4` 是唯一候选：+10.35（基线
     +5.16/+6.95），末段 Δeval std 2.77、最大跌幅 −4.44**，但仅单 seed。
   - 方向 B：固定 pursue 训练在两个 seed 上对训练对手都强
     （+32.55/+30.68），定性特化成立；但跨对手劣化幅度种子间差 120 分
     （straight −124.9 vs −3.6），故单 seed 混合实验的 worst-case 改善
     （−124.9→−65.1）**不能归因于 B1**。B1 未被证实；Shoot 上混合
     三对手全面变差（137.7→21.6）。
   - 方向 C：自博弈队伍回报差距巨大（sm_hself 平均差 1406.8，论文 1069.4），
     问题定义成立；动作层诊断已做（§5.3），但论文 checkpoint 反例说明
     同队同质与队伍强弱的关系不能外推。

---

## 1. 平台与环境

| 项 | 值 |
|---|---|
| GPU | 3 × RTX 4090D（24GB），驱动 595.71.05 / CUDA 13.2 |
| CPU | cgroup 配额 48 核（宿主 192 逻辑核） |
| RAM | 容器上限 240 GiB；campaign 均值约 44 GB、峰值约 50 GB |
| 磁盘 | `/root/autodl-tmp` 50 GB，campaign 结束使用约 5–6 GB |
| 软件 | Python 3.12.3、torch 2.8.0+cu128、JSBSim 1.1.6、gym 0.26.2、numpy 2.3.2 |
| 仓库 | `our-HARL`，分支 `repro/lag-paper-20261206`，基于 PKU-MARL/HARL `099d29e` |

**LAG 语义移植**：上游 HARL main 的 2v2 自博弈配置会因蓝方动作为 `None`
而崩溃；本项目移植论文官方仓库（`xiaxiaoguang/LightAircraftGame`）的
4-agent `multiplecombat_task.py`，并修复 numpy 2 的 `np.int`。
所有正式实验通过 `--load_config` 加载论文官方 `config.json` 副本。

---

## 2. 复现结果（seed 1，论文节点）

### 2.1 HAPPO

| 任务 | 510K ours / paper | 1.02M ours / paper | 1.5M ours / paper |
|---|---|---|---|
| NoWeapon HierarchySelfplay | -49.46 / -54.13 | -68.73 / -37.56 | -16.24 / 31.61 |
| NoWeapon Selfplay | +5.16 / -13.81 | -8.82 / -41.23 | -28.11 / -66.92 |
| NoWeapon vsBaseline | +31.70 / -109.71 | +31.79 / -95.81 | +32.55 / -96.68 |
| Shoot HierarchySelfplay | +661.48 / 385.27 | +1188.24 / 910.50 | +418.65 / 782.46 |
| Shoot HierarchyVsBaseline | +24.47 / 13.52 | +1266.83 / 25.07 | +1540.35 / 1090.17 |

**结论（OBSERVATION）**：510K 时五项均不低于论文；1.5M 时 2 项更低、3 项更高。
单 seed 下不能据此排名。`nw_vsbase` 是定性差异：本次在 540K 后保持在
+29.5～+33.5（无系统性下跌），论文全程 < −95；seed2 在 720K 已达 +32.21，支持这不是单 seed 偶发。
`nw_hself` 论文最终把两队都带到 ~+30，本次强队 +25.3/弱队 −57.8。

### 2.2 HASAC

| 任务 | 130K ours / paper | 370K ours / paper | 610K ours / paper |
|---|---|---|---|
| NoWeapon HierarchySelfplay | 29.01 / 30.14 | 26.41 / 30.25 | **31.47 / 30.20** |
| NoWeapon Selfplay | -10.18 / -24.88 | -1.62 / -31.12 | **8.12 / 7.82** |
| NoWeapon vsBaseline | 30.55 / 31.53 | 28.08 / 30.68 | **31.11 / 29.38** |
| Shoot HierarchySelfplay | 70.86 / -6.79 | 625.12 / 735.59 | 641.05 / 918.70 |
| Shoot HierarchyVsBaseline | 486.60 / 4.77 | 705.94 / 203.80 | 396.47 / 468.34 |

**结论（seed1）**：NoWeapon 三个任务 610K 差异 +0.3～+1.7，SAC 学习行为
高度复现；但 seed2 的 NoWeapon Selfplay 在 610K 为 **+0.20**（论文 7.82），
seed1/seed2 差 7.9 分，说明“高度复现”不能当作逐点可重复。
Shoot 两任务同量级但偏低（−15%～−30%），且 vsBaseline 的学习时间线
完全不同（本次 130K 已 486.6，论文 610K 才 468.3）。

**种子方差（seed1 vs seed2）**：HAPPO NoWeapon vsBaseline 在 seed1/seed2
的 1.02M 为 31.79/29.82（稳定在 +30 附近），支持“本次 HAPPO 学会该任务”
不是单 seed 偶发；自博弈 HierarchySelfplay 在 270K 为 -67.6/-177.3、1.44M 为 -14.0/-146.8、
1.47M 为 -9.5/-90.9、1.5M 为 -16.2/-89.7（论文 31.6），方差 >70；NoWeapon Selfplay 1.5M 为 -28.1/+9.3（论文 -66.9）；
HASAC NoWeapon Selfplay 610K 为 +8.12/+0.20（论文 7.82）；HASAC Shoot HierarchySelfplay 610K 为 641.1/851.3（论文 918.7），seed 差 210。
**HASAC/自博弈的单 seed 节点值不能作为算法结论**。

### 2.3 论文定性结论检验

| 结论 | 判定 |
|---|---|
| NoWeapon 上 HASAC 优于 HAPPO | 本次 HAPPO 在 NoWeapon 上强于论文（vsBase +32.5、Selfplay -28.1、Hself -16.2），HASAC 为 +31.1/+8.1/+31.5；Selfplay/Hself 上 HASAC 更好（+8.1 vs -28.1；+31.5 vs -16.2），vsBase 接近（+31.1/+32.5）。**部分一致（2/3 更好）** |
| HAPPO NoWeapon SelfPlay 崩溃 | 本次 -28.1 vs 论文 -66.9，崩得更浅；**未完全复现** |
| HAPPO ShootMissile 强 | HvsBase 1540 > 论文 1090；Hself 418 < 论文 782；**方向部分一致** |
| HAPPO 训练不稳定、评估波动 | sd(Δeval) 与 critic 指标同量级；**一致** |
| critic 不稳定与评估下跌相关 | 论文与本次均弱相关；**不成立（HYPOTHESIS）** |

---

## 3. 训练成本模型（实测）

### 3.1 HAPPO

- 每迭代（100 步/环境 × 12 线程 = 1200 env steps）：
  rollout **4.42–7.52 s**，train **0.17–0.36 s**；
- 完整 1.5M（1250 迭代）wall：**2.51–3.48 h**（论文 2.30–2.90 h）；
- 评估：50 次，均值 **20–80 s/次**（取决于回合长度与并发），占 wall 20–40%。

### 3.2 HASAC

- 每 1000 次循环（=1000 次 `train()` 调用，5 任务实测范围）：train **45–92 s**，
  env **34–47 s**，action **10–22 s**；
- 完整 700K（5 泳道并发实测）：**1.6–2.6 h/任务**（论文 1.35–1.62 h，差异来自并发/硬件）；
- 评估：40 回合，均值 20–90 s/次。

### 3.3 并行收益

- 单 lane 12 线程：225 FPS；
- 4 泳道聚合：888.5 FPS（3.95×）；5 泳道聚合：1082.0 FPS（4.81×）；
- 单 lane 吞吐在 4/5 泳道下不下降；
- 同时运行 6 条 lane（5 复现 + 1 创新）时训练进程 CPU 均值约 35 核（p95 41、峰值 47），仍在 48 核配额内。

### 3.4 Campaign 规模

- seed1 十组（HAPPO 7.5M + HASAC 3.5M 环境步）在 5 泳道 **6.10 h** 完成
  （02:42:50–08:48:36，含评估与并发争用）；
- 单 lane 顺序完成按成本模型约 **21 h**（5 泳道并发时各任务 wall 相加约 25.5 h，含评估竞争）；三张 4090D 的实际收益来自多 lane 并行，
  单 run 不会因多卡加速（无分布式训练）。
- 后续一次创新训练：HAPPO 1.5M ≈ 2.5–3.5 h；510K ≈ 0.9–1.3 h；
  HASAC 700K ≈ 2–2.5 h；250K ≈ 0.7–0.9 h。

---

## 4. 评估口径审计（本项目最重要的方法学发现之一）

**FACT**：`eval_average_episode_rewards` 是“回合 × agent”的回合总回报均值。
环境对同队奖励取平均，因此：

- 自博弈 4-agent：值 =（红队回报 + 蓝队回报）/2，`eval_max` = 较好队；
- vsBaseline 2-agent：值 = 红队回报，`eval_max == eval_average`；
- 评估环境无随机性（`MultipleCombatEnv` 不用 `np_random`；`LAGEnv.seed`
  是空实现），20/40 回合是同一条确定性轨迹的重复。

**后果**：论文 Table 1 的自博弈数值不是红队性能，且会掩盖严重队伍不对称。
例：HAPPO Shoot HierarchySelfplay 1.02M 的 910.50 实际是
（+1852.17 + −31.17）/2；本次 50 个评估点中两队平均差 1406.8（论文 1069.4）。
这直接影响对“HAPPO 协作能力”的解读，也是方向 C 的出发点。
机器可读分解（每个评估点的 avg / 强队 / 弱队）见
`experiments/2026-12-06/analysis/team_split/team_split.csv` 与 `paper_team_split.csv`。

---

## 5. 创新探索

### 5.1 方向 A：critic 稳定性

- 论文自身与本次运行都显示 critic loss/grad 高波动；但“波动与评估下跌
  时间重合”的相关性都很弱（value-loss std 的 |ρ|≤0.14，5 任务中 4 个符号
  一致；critic grad max 最大 |ρ|=0.275），**因果断言不成立**。
- 在 NoWeapon Selfplay 上运行了 510K 配置级消融（基线 seed1/seed2 同点
  +5.16/+6.95）：
  - `critic_epoch 5→3`：−15.67，Δeval std 34.1（基线 26.7/18.9）——
    **回报和稳定性都更差，拒绝**；
  - **关闭 ValueNorm：稳定性效应可复现，回报效应不可复现**。seed1
    +7.53、seed2 **−10.32**（基线 +5.16/+6.95）——seed2 未通过“不劣于
    基线”，**不能称为方法**。但稳定性指标两 seed 都低于两个基线：
    Δeval std 4.47/9.29 vs 26.7/18.9；最后 5 次 std 1.11/7.02 vs
    18.1/10.8；最大跌幅 −2.76/−13.03 vs −46.9/−23.8；全曲线 Δeval std
    9.68/15.77 vs 31.4/29.6。critic grad p95 16.8/17.3（基线 0.53），
    稳定性收益不是来自“梯度变小”，而是尺度/更新机制；
  - `Huber δ=1`：510K 为 −5.62，虽然 Δeval std 6.73、max drop −7.80、
    grad p95 0.49 都更温和，但最终回报低于基线，**拒绝**（再次说明
    “评估更稳”不等于“最终更好”）；
  - **`critic lr 5e-4→2.5e-4`：+10.35**，高于基线 +5.16/+6.95；
    Δeval std 2.77（基线 26.7/18.9）、最后 5 次 std 2.48（基线
    18.1/10.8）、最大跌幅 −4.44（基线 −46.9/−23.8）；critic grad p95
    0.687（基线 0.53/0.55，仅温和增大），grad spike 5.4。早期 60K 仍有
    −72.0 大跌（全曲线 Δeval std 28.2），因此改善集中在末段稳定性和
    最终回报。**单 seed/单任务/510K，需补 seed2 与 1.5M 复现**；
- **判定**：方向 A 的 **A4（critic lr 2.5e-4）是唯一候选**，满足
  “不劣于基线 + 末段稳定性改善 ≥20%”；A2、A3H 拒绝；关闭 ValueNorm
  只留下“稳定但可能停在更低水平”的 OBSERVATION（seed1 +7.53、
  seed2 −10.32），不是方法。

### 5.2 方向 B：对手多样性（B1 混合 baseline）

| 任务 | 模型 | 训练对手 | 池外对手 | 池外/held-out | worst |
|---|---|---|---:|---:|---:|
| NoWeapon | 固定 pursue (seed1) | +32.55 | maneuver −75.59 | straight −124.87 | −124.87 |
| NoWeapon | 固定 pursue (seed2) | +30.68 | maneuver −4.33 | straight −3.57 | **−4.33** |
| NoWeapon | 混合 (seed1) | +7.53 | −48.95 | −65.05 | −65.05 |
| Shoot | 固定 maneuver | +1540.35 | pursue +598.38 | dodge +137.66 | **+137.66** |
| Shoot | 混合 | +975.29 | +21.64 | +95.01 | +21.64 |

**修正后的结论**：两个 seed 的固定模型都学到“对训练对手强”
（+32.55/+30.68），定性特化成立；但跨对手劣化幅度在种子间从 −124.87
变到 −4.33（差 120 分）。混合模型 worst-case（−65.05）落在该区间内，
**因此单 seed 的“worst-case 改善 59.8”不能归因于 B1**。B1 在 NoWeapon
上**未被证实**，需要混合模型 seed2/配对设计；在 Shoot 上三对手全面变差，
当前配方不建议继续。**B1 不是已成立的通用方法。**

### 5.3 方向 C：Credit Assignment

- 队伍不对称已量化（见 §4）；方向 C 的问题定义成立。
- 动作层诊断（每个设置一个确定性评估回合、1000 步）：
  NoWeapon seed1 弱队（蓝）同队动作 TV 0.412 < 强队（红）0.799；
  seed2 720K 队伍强弱反转后，弱队（红）0.462 < 强队（蓝）0.807；
  Shoot seed1 弱队（蓝）0.425 < 强队（红）0.563。**三个设置都显示
  “弱队同队更同质”**，但论文作者的两个 checkpoint 给出了反例：
  NoWeapon 均衡模型（+32.7/+30.5）两队同队 TV 都约 0.49；Shoot 极端
  不对称模型（+1594.9/−30.0）反而是**强队**更同质（0.370 vs 0.568）。
  因此同队同质与队伍强弱的关系没有跨策略一致性，本项目的结果只能作为
  训练轨迹的诊断线索，不能作为普遍规律或因果解释。详见
  `analysis/team_split/*_actions.json`。
- 建议的下一实验：多 checkpoint/多回合的动作与事件级分析，再做团队奖励
  分解（个体态势 + 团队事件）的 510K 对照。

### 5.4 方向 D：层次化控制

- 高层动作离散、低层固定；D1（提高分辨率）可实施但改动动作空间；
  D2/D3（连续高层、联合训练低层）在 10h 窗口内不可验证。
- 本轮未启动；优先级低于 A/B/C。

---

## 6. 失败、偏差与限制

- **偏差 D1**：HASAC 两个 vsBaseline 任务预算 2M → 700K（覆盖 Table 1 的
  610K 节点）；已逐处披露。
- **偏差 D2–D4**：torch_threads 4→2、gym 0.21→0.26、env worker
  `torch.set_num_threads(1)`；仅性能/环境替代，六条 checkpoint 复算证明
  评估路径不变。
- **限制**：seed1 全量、seed2 6/6 完成；A 消融为单任务（A4 仅单 seed；A3NV 有 seed2 但回报未复现）；论文缺失超参数/硬件/种子说明；
  训练轨迹跨软件版本不可逐位复现；Shoot 任务对轨迹敏感。
- **失败记录**：`docs/failures.md`（F-PUSH 权限、F-EVAL-1/2、F-BUF、
  F-SYNC-EVAL）。

---

## 7. Git 与交付物

- 本地分支 `repro/lag-paper-20261206`，基于官方 HARL `main`；
- `origin` = `David-JayTao/our-HARL`，`upstream` = 本地官方 HARL 克隆；
- **推送被拒**：`seu_srtp_deploy` 只授权 SEU-SRTP，GitHub 返回
  “Permission to David-JayTao/our-HARL.git denied to deploy key”。
  所有提交在本地完整保留；需要用户提供可写凭据后 `git push`。
- 交付物清单见 README；实验产物在 `experiments/2026-12-06/`。

---

## 8. 十小时任务最终问题清单（答案）

1. **十组实验分别完成多少？** seed1 十组全部完成计划预算
   （HAPPO 5×1.5M；HASAC 5×700K；HASAC 最后评估在 610K，训练跑满 700K）。
   seed2 运行 6 个任务：**6 个全部完成**（happo_nw_vsbase、happo_nw_self、
   happo_nw_hself、hasac_nw_self、hasac_sm_hvsbase、hasac_sm_hself）。
2. **哪些完整达到论文训练预算？** seed1 十组、seed2 六组全部训练完成
   （HAPPO 1.5M；HASAC 700K；HASAC 末次评估在 610K）。
3. **哪些没完成？** 未启动的 4 个任务：happo_sm_hself_s2、
   happo_sm_hvsbase_s2、hasac_nw_hself_s2、hasac_nw_vsbase_s2；
   已运行的 16 组（seed1 10 + seed2 6）无部分完成。
4. **与论文差多少？** 见 §2 与 `analysis/paper_comparison.md`：
   HASAC NoWeapon 在 seed1 为 +0.3～+1.7（seed2 Selfplay +0.20）；HAPPO −364～+1242（单 seed，方差大）。
5. **HAPPO 每轮多少秒？** rollout 4.42–7.52 s + train 0.17–0.36 s
   （每轮 1200 env steps）。
6. **HASAC 每轮多少秒？** 1000 次循环约 90–150 s（5 任务实测：train 45–92 s +
   env 34–47 s + action 10–22 s）。
7. **单次完整实验多少小时？** HAPPO 2.51–3.48 h；HASAC 1.60–2.61 h（均为 5 泳道并发实测）。
8. **五任务两算法全部跑完多少小时？** 单 lane 约 21 h；5 泳道实测 6.10 h。
9. **三张 4090D 并行收益？** 单 lane 225 FPS → 5 泳道 1082 FPS（4.81×）；
   单 run 不变快，收益是总吞吐/多实验并行。
10. **CPU 是主要瓶颈吗？** HAPPO 是（JSBSim + 主进程串行，GPU 8–12%）；
    HASAC 的瓶颈是梯度更新（每步约 1 次更新，5 泳道下 actor 单次更新约 65–80 ms）。
11. **后续一次创新训练需要多少资源？** HAPPO 1.5M 2.5–3.5 h / 510K
    0.9–1.3 h（本次 510K 消融实测 49–56 min）；HASAC 700K 1.6–2.6 h /
    250K 0.7–0.9 h。
12. **哪些创新方向有初步实验支持？** B 的**问题定义**（两 seed 均显示
    对训练对手强、对未见对手弱）；C 的问题定义（队伍不对称；本项目 3 个设置
    均显示弱队同队动作更同质，但论文 checkpoint 出现反例（均衡模型两队均约 0.49；Shoot 强队更同质），未外推）；
    A 的“critic 高波动但非因果相关”；**`critic lr=2.5e-4` 是唯一候选**
    （+10.35，末段 Δeval std 2.77、最大跌幅 −4.44，单 seed）；关闭
    ValueNorm 只有稳定性效应可复现（+7.53/−10.32，回报不可复现）；
    critic_epoch=3 与 Huber δ=1 均失败。B1 的**方法效果未被证实**（单 seed
    改善落在固定模型种子方差内）。
13. **哪些继续/放弃？** 继续（需复现）：A4（critic lr 2.5e-4）
    需补 seed2、1.5M 与第二任务；B1 需先补混合模型 seed2/seed3 与配对
    设计，C 的多 checkpoint/事件级分析可继续。放弃/降级：A 的
    critic_epoch=3、Huber δ=1、ValueNorm 回报效应；B 的 Shoot 当前混合
    配方、D2/D3。A3NV 只保留“降低评估波动”的机制性观察。

---

## 9. 后续建议（按优先级）

1. 补 seed3 与 seed2 未启动的 4 个任务（至少前十组各 3 seeds），报告均值±范围；
2. 把评估协议改为**分别报告红/蓝队回报**，避免平均值掩盖队伍结构；
3. 方向 B：先补混合模型 seed2/seed3 与配对设计（当前 single-seed 改善
   落在固定模型的种子方差内）；再做池组成/比例消融；Shoot 当前配方放弃；
4. 方向 C：动作层诊断已给出“弱队同队更同质”的三设置一致性；下一步做
   多 checkpoint/事件级分析与团队奖励分解对照；
5. 方向 A：`critic lr=2.5e-4` 是唯一候选（+10.35，单 seed），需补 seed2、
   1.5M 与第二个任务；A3NV 只保留“降低评估波动”的机制性观察；
   暂不实现代码级 critic 干预；
6. 解决 our-HARL 推送权限后，将本地历史与产物推送到 origin。
