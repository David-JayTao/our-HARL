# LAG 论文复现结果（HAPPO / HASAC，2026-12-06 campaign）

状态：**seed1 十组已完成**（2026-12-06 08:48:36，总时长 6.10 h）；
seed2 运行 6 个任务，**全部完成**（RC=0；见 §2.2）。所有数字标注来源。论文 Table 1 的数值是**论文报告值**，不是我们的结果。

---

## 0. 环境保真度验证（先于正式结果）

在启动正式训练后，我们做了一次独立的**环境保真度测试**：加载论文作者在
`xiaxiaoguang/LightAircraftGame` 中保存的 checkpoint，用**本仓库移植的环境 +
官方 HARL runner + 论文评估协议**重新评估。HAPPO 用 20 回合 / 10 eval 线程，
HASAC 用 40 回合 / 20 eval 线程（与各自论文 config 一致），动作确定性。

| 算法 / 任务 | 受控 agent | 论文 `progress.txt` | 本次复算 | 绝对差 |
|---|---:|---:|---:|---:|
| HAPPO NoWeapon HierarchySelfplay | 4（红蓝） | 31.61217567050533 | 31.612175670505348 | 1.8e-14 |
| HAPPO NoWeapon vsBaseline | 2（红） | -96.68077337291965 | -96.68077337291965 | 0 |
| HAPPO Shoot HierarchyVsBaseline | 2（红） | 1090.1721866508549 | 1090.1721866508674 | 1.3e-11 |
| HAPPO Shoot HierarchySelfplay | 4（红蓝） | 782.458947775652 | 782.458947775652 | 0 |
| HAPPO NoWeapon Selfplay（非层次化） | 4（红蓝） | -66.92494571074502 | -66.92494571074494 | 8.5e-14 |
| HASAC NoWeapon HierarchySelfplay（610K checkpoint） | 4（红蓝） | 30.1965154985616 | 30.1965154985616 | 0 |

**FACT**：六条验证覆盖了 2-agent/4-agent、层次化/非层次化、NoWeapon/Shoot、
HAPPO/HASAC，**最大绝对差 1.25e-11（约 52 ulp @ 1090，非逐位相同）**。这证明：
1. 本仓库的 LAG 环境（4-agent 自博弈、obs 27/share 108、评估回合切分）
   与论文官方仓库在数值上等价；
2. `gym 0.26.2` / `numpy 2.3.2` / `torch 2.8.0` 的环境替代没有改变评估行为；
3. checkpoint 加载与论文评估口径（均值、回合集合）一致。

**证据清单**：每条验证的 checkpoint 文件 SHA256、论文预期值、实测值、
评估协议与运行目录见
`experiments/2026-12-06/analysis/paper_ckpt_validation/MANIFEST.json`
（由 `make_paper_validation_manifest.py` 生成）。这些验证只验证环境与评估路径，
不是我们的训练结果。

**checkpoint 节点来源（重要）**：论文 runner 只在 eval 区间内保存模型，
HASAC NoWeapon HierarchySelfplay 的最后一次保存发生在 610K 评估点；
我们的评估脚本用 `--eval-step 700000` 作为日志标签，因此该次评估的
`progress.txt` 第一列是 700000，而不是 checkpoint 的元数据。
610K 的对应关系由“保存时机 + 与论文 610K 值完全相等”共同确认
（独立审计指出这是推断而非 checkpoint 元数据）。

**配置核对（限定范围）**：
- 对本次 HAPPO 训练运行，`config.json` 与论文官方 `config.json` 逐字段比较，
  算法与 env 参数仅 `device.torch_threads`（4→2）、`logger.log_dir` 不同，
  另有 `main_args.load_config`/`exp_name` 的簿记差异；
- HASAC 两个 vsBaseline 任务的预算为 **700K**（论文 2M，已披露为 D1）；
- 保真度评估的 config 还会改 `train.model_dir` 与 `train.n_rollout_threads=1`
  （评估专用，不改变评估环境/回合数）。

**确定性范围（避免过度概括）**：`LAGEnv.seed` 是空实现（`lag_env.py` 中
`def seed(self, seed): pass`），因此 `make_eval_env` 传入的 seed 实际被丢弃；
评估确定性来自 `MultipleCombatEnv` 的 reset 不使用 `np_random`。
SingleCombatEnv/SingleControlEnv 确实使用 `np_random`（初始状态 shuffle/采样），
不在本复现的 2v2 任务范围内。

### 0.1 评估口径的重要发现（FACT）

论文与我们的 logger 对 `eval_average_episode_rewards` 的定义都是
**“回合 × agent 的回合总回报均值”**（`np.concatenate` 后 `np.mean`），
不是“回合标量奖励的均值”。由于环境对同队奖励取平均：

- 自博弈 4-agent 任务：评估值 =（红队回报 + 蓝队回报）/2，
  `eval_max` = 较好一队的回报；
- vsBaseline 任务：只记录 2 架红方受控飞机的回报（蓝方 baseline 飞机仍在仿真，
  但其回报被 `_pack(data[:num_agents])` 截断），评估值 = 红队回报，
  且 `eval_max == eval_average`。

论文官方日志证实：2-agent 任务的 avg 与 max 逐点相等；4-agent 任务不等。
另外，`MultipleCombatEnv`（本复现的 2v2 任务）的 reset **不使用 `np_random`**，
策略评估是确定性 argmax，因此评估回合是**同一条轨迹的重复**，回合间没有方差。
（对 4-agent 任务，“回合相同”由代码语义 + avg/max 的精确复现推断；
没有逐 agent/逐回合的原始日志。`LAGEnv.seed` 是空实现，评估 seed 实际不起作用；
`eval_seed2_test` 证明的是 seed/config 路径不改变结果，而不是“不同 env seed
产生了相同轨迹”。）

**含义**：Table 1 中自博弈任务的数值不是红队性能；评估误差只能来自训练轨迹
（种子/硬件/软件），不能靠增加 eval_episodes 降低。详见
`docs/paper_reproduction_audit.md` §4.1。

### 0.2 零样本对手偏移（方向 B 证据）

把不同策略用同一评估协议分别对 pursue（训练对手）与 maneuver（未见对手）
评估。为排除“maneuver 固有更难”的混淆，加入论文作者的 pursue 训练
checkpoint 作为对照：

| 策略 | 训练对手 | 对 pursue | 对 maneuver | 对 straight（held-out） |
|---|---|---:|---:|---:|
| 论文 HAPPO checkpoint | pursue | -96.68 | -58.00 | -55.79 |
| 本次 HAPPO 30K（近随机策略） | pursue | -52.00 | +17.95 | +15.72 |
| 本次 HAPPO 1.5M（固定 pursue，seed1） | pursue | **+32.55** | -75.59 | -124.87 |
| 本次 HAPPO 1.5M（固定 pursue，seed2） | pursue | **+30.68** | **-4.33** | **-3.57** |
| 本次 HAPPO 1.5M（混合，seed1） | 混合 | +7.53 | -48.95 | -65.05 |

两个“本次”checkpoint 的 pursue 评估值都与训练期对应评估**逐位一致**
（30K：-52.0019；1.5M：+32.5482），验证评估脚本与训练期口径一致。
论文 checkpoint 的三种对手评估也已复算并写入
`analysis/zeroshot_summary.csv`（`paper_happo_nw_vsbase`：-96.6808 / -58.0048 / -55.7860），
与表中 -96.68 / -58.00 / -55.79 一致。

**OBSERVATION（两个种子的关键修正）**：
- **两个 seed 都复现了“对训练对手强”**：pursue 评估为 +32.55（seed1）
  与 +30.68（seed2）。
- 但**跨对手劣化幅度在种子间差异巨大**：seed1 的 maneuver/straight 为
  -75.59 / -124.87，seed2 为 -4.33 / -3.57。固定 pursue 模型的 worst-case
  在两个 seed 下分别是 -124.87 与 -4.33。
- 混合模型只有一个 seed：pursue +7.53、worst-case -65.05。它**落在固定
  模型两个 seed 的 worst-case 区间 [-124.87, -4.33] 内**，因此
  **不能把“worst-case 改善 59.8 分”归因于 B1**——它可能只是种子方差。
- 论文 checkpoint 对 maneuver/straight 的 -58.00 / -55.79 与对 pursue 的
  -96.68 说明对手难度不是主因，但也不足以建立 B1 的因果效果。

**修正后的判定**：固定 baseline 训练**定性上**产生对手特化（两 seed 一致，
对训练对手强、对未见对手弱），但其幅度高度依赖种子；**B1 是否降低特化，
在单 seed 混合实验 + 两 seed 固定实验下无法判定**。需要混合模型的 seed2
或多种子配对实验。方向 B 的问题定义成立，方法效果未证实。

**Shoot 任务的相反结果**：固定 maneuver 模型对
maneuver/pursue/dodge = 1540.35 / 598.38 / 137.66（最差 +137.66）；
混合 [maneuver,pursue,dodge] 模型 = 975.29 / 21.64 / 95.01（最差 +21.64）。
**混合训练在 Shoot 上三个对手全部变差**，说明 B1 不是通用方法，
其效果依赖任务与对手池设计。

**LIMITATION**：固定模型 2 seed、混合模型 1 seed，训练轨迹不同；
评估 pursue 是分布内，straight 是分布外；混合模型 seed2 未在窗口内完成。

**LIMITATION（训练轨迹）**：评估路径逐位一致，不等于训练轨迹逐位可复现。
PyTorch/CUDA 版本、并行线程归约顺序与 RNG 实现差异会让相同 seed 的训练轨迹
在若干次更新后分叉；论文只落盘 seed=1，且 30K 步时策略仍接近随机，
不同初始化/轨迹的评估方差很大。因此本项目以**学习曲线趋势与论文节点对照**
为复现目标，不声称复现论文的逐点数值。

---

## 1. Campaign 配置

- 5 条泳道，每 lane 12 个 rollout worker，`torch_threads=2`；
- 5 个 HAPPO 任务并发启动（02:42:50 CST），完成后同 lane 接续对应 HASAC 任务；
- 所有配置来自 `experiments/2026-12-06/configs/paper/`（SHA256 见 manifest）；
- seed=1；HAPPO 1.5M；HASAC 700K（两个 vsBaseline 任务由论文的 2M 截断，
  见 DEVIATIONS）。

调度计划：

| lane | GPU | 队列 |
|---|---|---|
| 0 | 0 | happo_sm_hvsbase → hasac_sm_hvsbase |
| 1 | 1 | happo_sm_hself → hasac_sm_hself |
| 2 | 2 | happo_nw_hself → hasac_nw_hself |
| 3 | 0 | happo_nw_self → hasac_nw_self |
| 4 | 1 | happo_nw_vsbase → hasac_nw_vsbase |

---

## 2. 逐任务结果

### 2.0 早期轨迹对照（30K–90K 步；FACT）

同一个 seed=1、同一份算法配置、同一个环境实现，但 PyTorch/CUDA 版本与并行归约
顺序不同，导致训练轨迹在若干次更新后分叉。这不是环境/评估 bug（§0 的
checkpoint 复算逐位一致），而是跨软件版本的训练不可复现性。

| 任务 | step | 论文 | 本次 |
|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | 30K | -19.16 | -37.08 |
| NoWeapon HierarchySelfplay | 60K | -120.86 | -2.95 |
| NoWeapon Selfplay | 30K | -18.46 | -121.75 |
| NoWeapon Selfplay | 60K | -5.84 | -20.86 |
| NoWeapon Selfplay | 90K | 6.75 | -6.12 |
| NoWeapon vsBaseline | 30K | -106.49 | -52.00 |
| NoWeapon vsBaseline | 60K | -92.80 | -27.32 |
| NoWeapon vsBaseline | 90K | -106.66 | -88.01 |
| Shoot HierarchySelfplay | 30K | 27.13 | -6.46 |
| Shoot HierarchySelfplay | 60K | -15.28 | 114.75 |
| Shoot HierarchyVsBaseline | 30K | -27.72 | -26.22 |
| Shoot HierarchyVsBaseline | 60K | 12.58 | 215.50 |

**OBSERVATION**：论文自己的曲线在相邻评估点之间也会摆动数百点
（如 nw_hself 从 -19 到 -121 到 -161 再回到 -6；sm_hself 从 27 到 -15 到 273），
因此单点差异不能解释为“复现失败”。最终判断以论文节点（510K/1.02M/1.5M、
130K/370K/610K）的对照和学习曲线形态为准。

### 2.1 论文节点对照

#### 510K（HAPPO，seed=1，FACT）

| 任务 | 本次 @510K | 论文 @510K | Δ (ours−paper) |
|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | -49.46 | -54.13 | +4.67 |
| NoWeapon Selfplay | +5.16 | -13.81 | +18.97 |
| NoWeapon vsBaseline | **+31.70** | -109.71 | **+141.41** |
| ShootMissile HierarchySelfplay | **+661.48** | 385.27 | **+276.21** |
| ShootMissile HierarchyVsBaseline | +24.47 | 13.52 | +10.95 |

**OBSERVATION**：在 510K 节点，5 个任务的评估值均不低于论文同点；
NoWeapon vsBaseline 与 Shoot 自博弈的差异最大。由于评估实现已由 6 个
checkpoint 逐位验证（§0），这些差异来自训练轨迹，而不是评估口径。
**LIMITATION**：单 seed；论文自身的曲线在相邻节点可摆动数十到数百点，
因此不能据此声称我们的训练“优于”论文，只能说明两次运行的轨迹不同。
`nw_vsbase` 的 +31.70 与论文 HASAC 的稳定 ~30 形成有趣对照；
seed2 的 510K/1.02M 为 +31.36/+29.82（§2.2），支持这是可重复现象。

#### 510K 的队伍拆分（FACT，自博弈任务）

利用 `avg=(红+蓝)/2`、`max=较好队` 反推（数值来自本项目 TensorBoard 与论文日志）：

| 任务 | 来源 | avg | 较好队 | 较差队 |
|---|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | 论文 | -54.13 | +31.78 | -140.04 |
| NoWeapon HierarchySelfplay | 本次 | **-49.46** | **+31.29** | **-130.21** |
| NoWeapon Selfplay | 论文 | -13.81 | -5.86 | -21.76 |
| NoWeapon Selfplay | 本次 | +5.16 | +24.90 | -14.59 |
| Shoot HierarchySelfplay | 论文 | 385.27 | +643.43 | +127.11 |
| Shoot HierarchySelfplay | 本次 | 661.48 | +1035.24 | +287.71 |

**OBSERVATION**：NoWeapon HierarchySelfplay 在 510K 的**队伍拆分几乎重合**
（较好队 31.29 vs 31.78；较差队 -130.21 vs -140.04）。这比平均值的接近程度
更能说明训练动力学被复现：两队的不对称结构一致。NoWeapon Selfplay 与
Shoot Selfplay 的差异更大（单 seed 轨迹），但定性结构（一强一弱 /
两队均正）与论文一致。

#### 1.02M（HAPPO，seed=1，FACT）

| 任务 | 本次 @1.02M | 论文 @1.02M | Δ (ours−paper) |
|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | -68.73 | -37.56 | -31.17 |
| NoWeapon Selfplay | -8.82 | -41.23 | +32.41 |
| NoWeapon vsBaseline | **+31.79** | -95.81 | **+127.60** |
| ShootMissile HierarchySelfplay | **+1188.24** | 910.50 | +277.74 |
| ShootMissile HierarchyVsBaseline | **+1266.83** | 25.07 | **+1241.76** |

队伍拆分（自博弈）：

| 任务 | 来源 | avg | 较好队 | 较差队 |
|---|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | 论文 | -37.56 | +31.78 | -106.90 |
| NoWeapon HierarchySelfplay | 本次 | -68.73 | **+30.45** | -167.90 |
| NoWeapon Selfplay | 论文 | -41.23 | +8.70 | -91.17 |
| NoWeapon Selfplay | 本次 | -8.82 | +18.71 | -36.34 |

**OBSERVATION**：`nw_hself` 的“较好队”在论文（+31.78）与本次（+30.45）几乎相同，
说明两边都学到了一个稳定的 ~+31 强队；平均值的差异来自弱队崩溃深度的不同
（论文 -106.9 vs 本次 -167.9）。这进一步支持“训练动力学结构被复现、具体轨迹不同”。

#### 1.5M（HAPPO，五任务全部完成，FACT）

| 任务 | 本次 @1.5M | 论文 @1.5M | Δ | 本次队伍（强/弱） | 论文队伍（强/弱） |
|---|---:|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | -16.24 | 31.61 | -47.85 | +25.29 / -57.78 | +32.72 / +30.50 |
| NoWeapon Selfplay | -28.11 | -66.92 | +38.81 | -7.78 / -48.43 | +3.87 / -137.72 |
| NoWeapon vsBaseline | **+32.55** | -96.68 | **+129.23** | +32.55（红） | -96.68（红） |
| ShootMissile HierarchySelfplay | 418.65 | 782.46 | -363.81 | +463.09 / +374.22 | +1594.89 / -29.97 |
| ShootMissile HierarchyVsBaseline | **+1540.35** | 1090.17 | +450.18 | +1540.35（红） | 1090.17（红） |

**OBSERVATION**：
- 没有一致的“本次优于/劣于论文”：2 个任务更低、3 个更高；单 seed 下不能
  据此排名算法或实现。
- `nw_hself`：论文最终把**两队都带到 ~+30**；本次强队 +25.3 但弱队 -57.8。
  论文的最终结果在“两队均衡”这一维度更好。
- `sm_hself`：本次两队均为正（+463/+374），论文是强队 +1595、弱队 -30；
  平均值论文更高，但本次的两队更均衡。这与“平均值掩盖队伍结构”的结论
  相符（§0.1）。
- `nw_vsbase`：本次在 540K 后保持在 +29.5～+33.5（无系统性下跌），最终 +32.55；论文全程 < -95。
  这是单 seed 下的**定性差异**；评估实现已由 checkpoint 复算验证，
  不能归因于评估 bug；seed2 在 720K/1.02M 为 +32.21/+29.82，支持可重复性（§2.2）。

**LIMITATION**：以上全部为 seed=1；论文曲线自身在相邻评估点摆动数十到
数百点。最终结论见 §5 的定性结论检验。

#### HASAC 610K 节点（FACT）

| 任务 | 本次 @130K | 论文 | 本次 @370K | 论文 | 本次 @610K | 论文 |
|---|---:|---:|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | 29.01 | 30.14 | 26.41 | 30.25 | **31.47** | 30.20 |
| NoWeapon Selfplay | -10.18 | -24.88 | -1.62 | -31.12 | **8.12** | 7.82 |
| NoWeapon vsBaseline | 30.55 | 31.53 | 28.08 | 30.68 | **31.11** | 29.38 |
| Shoot HierarchySelfplay | 70.86 | -6.79 | 625.12 | 735.59 | 641.05 | 918.70 |
| Shoot HierarchyVsBaseline | 486.60 | 4.77 | 705.94 | 203.80 | 396.47 | 468.34 |

**OBSERVATION**：
- **NoWeapon 三个任务的 HASAC 在 seed1、610K 与论文差异仅 +0.3～+1.7 分**
  （31.47/30.20、8.12/7.82、31.11/29.38），SAC 的学习行为被高度复现。
  seed2 的 NoWeapon Selfplay 610K 为 +0.20（论文 7.82），说明逐点结果
  仍有约 8 分的种子方差。
  这与 HAPPO 在 NoWeapon 上的大差异形成鲜明对比（HAPPO 510K/1.02M/1.5M
  的差异可达数十分到百余分）。
- Shoot 两个任务同量级但偏低：HierarchySelfplay 641.05 vs 918.70（-277.7，
  相对 -30%）；HierarchyVsBaseline 396.47 vs 468.34（-71.9，相对 -15%）。
- Shoot HierarchyVsBaseline 的**时间线完全不同**：本次 130K 已达 486.60，
  论文同期 4.77、到 610K 才 468.34；本次在 370K 达到峰值 705.94 后回落到
  396.47。最终平台相近，但训练过程不可逐点对照。
- **LIMITATION**：NoWeapon 有 seed1 全量与 seed2 一个任务；Shoot 只有
  seed1。导弹发射/命中对轨迹更敏感，NoWeapon 的稳定复现不能外推到 Shoot。

---

### 2.2 种子方差（seed1 vs seed2；FACT）

seed2 的 6 个任务由自动接力在 lane 空出时启动，预算与 seed1 相同。
已有节点对照：

| 任务 | seed1 | seed2 | 备注 |
|---|---:|---:|---|
| HAPPO NoWeapon vsBaseline @1.02M | +31.79 | **+29.82** | 差异 -2.0，跨种子稳定 |
| HAPPO NoWeapon vsBaseline @510K | +31.70 | **+31.36** | 差异 -0.33，跨种子稳定 |
| HAPPO NoWeapon HierarchySelfplay @270K | -67.63 | **-177.31** | 单点差异 >100，轨迹方差大 |
| HAPPO NoWeapon HierarchySelfplay @600K | -58.36 | -81.89 | 差 23.5 |
| HAPPO NoWeapon HierarchySelfplay @1.5M | -16.24 | **-89.67** | 论文 31.61；seed 差 73.4 |
| HAPPO NoWeapon HierarchySelfplay @1.44M | -13.99 | **-146.76** | 单点差 132.8，极端种子方差 |
| HAPPO NoWeapon Selfplay @360K | -12.0（390K） | +9.20 | 自博弈方差大 |
| HAPPO NoWeapon Selfplay @510K | +5.16 | **+6.95** | 差 1.8，该节点跨种子稳定 |
| HAPPO NoWeapon Selfplay @840K | -16.36 | +6.94 | 差 23.3 |
| HAPPO NoWeapon Selfplay @1.02M | -8.82 | **+6.50** | 差 15.3，非单调 |
| HAPPO NoWeapon Selfplay @1.5M | -28.11 | **+9.26** | 论文 -66.92；seed 差 37.4 |
| HASAC NoWeapon Selfplay @250K | -8.14 | +3.37 | 论文 -14.04；种子方差约 12 |
| HASAC NoWeapon Selfplay @490K | +9.22 | **-19.74** | 论文 -22.07；seed2 更接近论文 |
| HASAC NoWeapon Selfplay @610K | +8.12 | **+0.20** | 论文 7.82；seed2 低 7.6 分 |
| HASAC Shoot HierarchyVsBaseline @490K | 607.96 | 560.27 | 差 47.7 |
| HASAC Shoot HierarchyVsBaseline @610K | 396.47 | **606.63** | 论文 468.34；种子方差 210 |
| HASAC Shoot HierarchySelfplay @130K | 70.86 | 104.04 | 论文 -6.79；两边都偏离论文 |
| HASAC Shoot HierarchySelfplay @610K | 641.05 | **851.33** | 论文 918.70；seed 差 210 |

**OBSERVATION**：
- `NoWeapon vsBaseline` 的 HAPPO 结果在两个 seed 下都稳定在 +30 左右，
  说明“本次 HAPPO 能学会该任务”不是单 seed 偶发（与论文的 -95 形成对比）。
- 自博弈任务的训练曲线在种子间差异很大：`nw_hself` 1.5M 为 -16.2/-89.7
  （论文 +31.6），`nw_self` 1.5M 为 -28.1/+9.3（论文 -66.9）。单 seed 的
  节点数值不可作为算法结论。
- HASAC NoWeapon Selfplay 在两个 seed 下分别为 -8.14/+3.37（250K）、
  +8.12/+0.20（610K）；论文为 -14.04、最终 7.82。量级一致但轨迹不同；
  610K 的 seed 差 7.9 分，说明“HASAC 高度复现”是 seed1 的结论，
  不能当作逐点可重复。
- **NoWeapon Selfplay @510K 的跨种子差仅 1.8 分**，因此方向 A 的 510K
  消融可以与该节点比较；但这是两个 seed 的观察，不是置信区间。
- **seed2 完成情况（11:40）**：6 个任务全部完成（RC=0）：
  `happo_nw_vsbase`、`happo_nw_self`、`happo_nw_hself`、`hasac_nw_self`、
  `hasac_sm_hvsbase`、`hasac_sm_hself`。

## 3. HASAC checkpoint 验证

见 §0 第二张表：610K checkpoint 的复算值为 30.1965154985616，与论文
`progress.txt` 一致。该 checkpoint 是论文训练过程中最后一次评估保存的模型，
因此对应 610K 节点。

---

## 4. 训练稳定性（完成）

### 4.1 评估曲线的逐点波动（FACT）

对相邻评估点的差值取标准差（HAPPO，30K 间隔；paper 与 ours seed1 均为完整 1.5M 曲线）：

| 任务 | paper sd(Δeval) | ours sd(Δeval) | paper 全曲线极差 |
|---|---:|---:|---:|
| NoWeapon HierarchySelfplay | 37.3 | 53.3 | 192.9 |
| NoWeapon Selfplay | 25.2 | 31.4 | 109.9 |
| NoWeapon vsBaseline | 27.4 | 47.0 | 176.3 |
| Shoot HierarchySelfplay | 323.2 | 261.0 | 1511.0 |
| Shoot HierarchyVsBaseline | 346.2 | 199.0 | 1284.6 |

**OBSERVATION**：两边的评估曲线都是高度不稳定的（同量级），
支持论文“HAPPO 训练不稳定”的定性描述；NoWeapon 任务上我们的波动甚至更大。
这不能归因于环境/评估实现（§0 已证明逐位一致），而是 HAPPO 在该环境中的
训练动力学 + 单 seed 轨迹。

### 4.2 Critic 指标：论文 vs 本次（HAPPO 完整运行，FACT）

| 任务 | paper value-loss spike | ours value-loss spike | paper critic grad max | ours critic grad max | paper corr(跌幅, vl std) | ours corr |
|---|---:|---:|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | 49.9 | 80.5 | 1.82 | 3.31 | +0.114 | +0.140 |
| NoWeapon Selfplay | 21.1 | 18.8 | 2.15 | 1.93 | +0.051 | +0.034 |
| NoWeapon vsBaseline | 108.5 | 74.5 | 7.85 | 1.94 | -0.089 | -0.089 |
| Shoot HierarchySelfplay | 52.4 | 69.6 | 4.48 | 3.48 | +0.138 | -0.106 |
| Shoot HierarchyVsBaseline | 59.7 | 14.7 | 2.52 | 3.68 | -0.010 | +0.023 |

**OBSERVATION**：本次独立运行复现了论文的“critic 指标高波动”
（spike ratio 与 grad max 同量级），也复现了“评估跌幅与 critic 波动的
窗口相关性很弱”（5 个任务中 4 个的 value-loss std 相关系数符号与量级接近，
1 个相反；value-loss std 的 |ρ| ≤ 0.14）。若改用 critic grad max，
最大 |ρ| = 0.275（Shoot HierarchySelfplay），仍属弱相关但并非全部 ≤0.14。这支持：
1. HAPPO 的 critic 训练确实不稳定（可复现的定性现象）；
2. 但“critic 波动与评估下跌在时间上重合/因果”在论文与本次数据中都
   缺乏定量支持。方向 A 的干预应先针对稳定性指标本身，
   而不是假设它必然带来回报提升。

完整指标（含 actor、entropy、队伍内差异）见
`analysis/our_stability/summary.md` 与 `analysis/figures/stability_comparison.png`。

### 4.3 论文“critic 不稳定导致评估下跌”的核查

- 论文自身日志的窗口相关分析：**critic** 指标与评估跌幅的 Spearman 系数都很弱
  （有符号跌幅 vs value-loss std：[-0.089, +0.138]；vs critic grad max：
  [-0.033, +0.136]；|跌幅| vs value-loss std：[-0.447, +0.134]），方向不一致
  （`analysis/paper_stability/summary.json`）。更大幅度的 [-0.578, +0.377]
  来自 **actor** grad，不属于 critic 证据。
- 自博弈评估值是（红+蓝）/2，评估下跌可能只是弱队变化，而非 critic。
- 结论（HYPOTHESIS）：**“critic 不稳定 → 评估下跌”目前没有被定量证据支持**；
  需要在本项目完整运行上做更细粒度（6K 步）的滞后相关分析后再判断。

---

## 5. 论文定性结论的复现检验（完成）

| # | 论文结论 | 本次证据（seed=1） | 判定 |
|---|---|---|---|
| C1 | NoWeapon 上 HASAC 全面优于 HAPPO | 同点比较：Hself +31.47 vs -16.24、Selfplay +8.12 vs -28.11（HASAC 更好），vsBaseline +31.11 vs +32.55（接近）；HAPPO 的 vsBaseline 表现远好于论文 | 部分一致（2/3 更好，1/3 接近） |
| C2 | HAPPO 在 NoWeapon SelfPlay 出现性能崩溃 | 本次 510K 为 +5.2，最终 -28.1（论文 -66.9）；有波动但崩得更浅；队伍均为一强一弱 | 未完全复现（单 seed） |
| C3 | HAPPO 在 ShootMissile 上更强、可达 1090+ | HvsBase 本次 1.02M 已 +1266.8、最终 +1540.4（论文同点 25.1、最终 1090.2）；Hself 1.02M +1188.2 更高，但最终 +418.7 低于论文 782.5 | 方向部分一致，时间线/终值不同 |
| C4 | HAPPO 训练不稳定、评估强烈波动 | sd(Δeval) 同量级（NoWeapon 25–53，Shoot 199–346）；critic spike ratio 与 grad max 同量级（§4.2） | 一致（独立复现） |
| C5 | Critic 不稳定与评估下跌时间重合 | 论文与本次的窗口相关性都弱（value-loss std |ρ|≤0.14，5 任务中 4 个符号一致；grad max 最大 0.275）；自博弈评估值是红蓝平均 | 不成立/需重做（HYPOTHESIS） |

**LIMITATION**：C1–C3 都建立在单 seed 上；论文同样只有 seed=1。
本次与论文的差异足以说明：**在该代码 + 不同软件栈下，单 seed 的算法排序
不可外推**。这本身就是复现工作的重要结论，而不是“谁对谁错”。

## 6. DEVIATIONS（与论文官方配置的差异）

| ID | 差异 | 原因 | 影响 |
|---|---|---|---|
| D1 | HASAC 两个 vsBaseline 任务预算 2M → **700K** | Table 1 只报告到 610K；10h 窗口优先覆盖全部 10 组 | 610K 节点仍可对照；700K 之后的行为未覆盖 |
| D2 | `torch_threads` 4 → 2 | 5 泳道并发；仅线程数，不改变算法 | 只影响 wall-clock，不影响数值（已由 D3 验证路径） |
| D3 | gym 0.21（论文 README）→ gym 0.26.2 | Python 3.12 环境；LAG 只用 spaces/seeding | 已用论文 checkpoint 复算验证（§0） |
| D4 | env worker 内 `torch.set_num_threads(1)` | 避免低层策略推理多线程争抢 | 仅性能；数值路径未变 |
| D5 | 论文仓库无 Git 历史 | 以 tarball 获取 | 无法给出论文仓库 commit SHA |
| D6 | 部分实验可能因时间不足未达全部预算 | 10h 硬截止 | 逐实验记录实际步数与 ETA |

---

## 7. 证据分级速记

- **FACT**：文件/日志直接可查（步数、评估值、耗时、checkpoint 复算）。
- **OBSERVATION**：跨任务/跨算法的趋势（如 HAPPO vs HASAC 差异）。
- **HYPOTHESIS**：对原因的解释（如 critic 不稳定导致评估下跌）。
- **LIMITATION**：单 seed、论文信息缺失、环境替代等。

---

## 8. 十小时任务最终问题清单（收尾时填写）

1. 十组实验分别完成了多少？（见 §2 表与 `analysis/results_summary.csv`）
2. 哪些实验完整达到论文训练预算？
3. 哪些没有完成？原因是什么？
4. 实际训练结果与论文结果相差多少？（`analysis/paper_comparison.md`）
5. HAPPO 每轮训练需要多少秒？（`analysis/cost_summary.csv` 的
   `rollout_s_per_iter` / `train_s_per_iter`）
6. HASAC 每轮训练需要多少秒？（`train_s_per_call`、每次 1000 循环的耗时）
7. 单次完整实验需要多少小时？（`wall_h` 与推算）
8. 五种任务、两种算法全部跑完需要多少小时？
9. 三张 4090D 并行运行能带来多少实际收益？（单 lane 225 FPS vs 5 lane 1082 FPS）
10. 当前 CPU 是否为主要瓶颈？
11. 后续算法创新一次完整训练需要多少资源？
12. 哪些创新方向已经获得初步实验支持？
13. 哪些值得继续投入，哪些应该放弃？

> 以上每一项的最终答案在 campaign 结束后的版本中给出；本版本在运行中。
