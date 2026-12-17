# 2026-12-17 All-LAG 复现与训练成本最终报告

- 窗口：2026-12-17 13:41 – 23:05 CST（约 9.4 h 训练；原任务 10h 窗口；START 03:31:34 硬截止 23:31:34）
- 资源：3 × RTX 4090 D（24 GB，容器热扩容后可见 3 卡）、cgroup 48 核、240 GiB 内存
- 代码：`our-HARL` 分支 `repro/iclr2024-lag-fig10c-20261217`；本 campaign 起始 commit `8ea17a0`，后续报告提交见 git log
- 旧数据保留：`experiments/iclr2024_lag_fig10c/`（ICLR 旧 campaign，含 MAPPO 10M 完成与旧 HASAC 4.8M partial）；`experiments/2026-12-06/`（2025 LAG 论文历史 campaign，只读）

## 1. 目标与范围

1. 所有实验 **seed=1**。
2. 完成 HARL/LAG 相关实验：ICLR 2024 HASAC Figure 10(c)（`2v2/NoWeapon/vsBaseline`，10M env steps，MAPPO/HAPPO/HASAC）与官方 LAG 仓库/论文 Table 1 的 10 组训练任务（5 个 2v2 任务 × HAPPO 1.5M / HASAC 700K 或 2M），达到官方预算即退出并记录完整 wall time。
3. 对 HARL 官方所有 LAG 训练任务配置做短时成本探针，给出 1 GPU + 16 CPU 核口径的训练时间成本预测，并尽量多跑完整实验以获得更好曲线。

## 2. 执行过程

| 时间（CST） | 事件 |
|---|---|
| 13:41:01 | 新 campaign 7 条 lane 启动（ICLR HAPPO/HASAC + 5 个官方 HASAC 任务）；monitor 每 30 s 更新 |
| 13:45–14:12 | 72 组成本探针利用剩余 CPU 并行/顺序跑完（36 成功、36 上游不兼容失败，见 `failures.md`） |
| 14:11–14:13 | 利用空闲 CPU/GPU 余量提前启动 2 个官方 HAPPO 任务（`sm_hvsbase`、`nw_hself`）；调度器 v3/v4 接管与全局 pending 队列 |
| 16:12–16:41 | 700K HASAC 三任务依次完成（exit 0）；pending 的 3 个 HAPPO 自动启动 |
| 17:09–19:52 | 5 个 HAPPO 1.5M 任务全部完成（exit 0） |
| 19:25–20:36 | 2 个 2M HASAC 任务完成（exit 0）；官方 LAG 10 组全部完成 |
| 20:59:21 | ICLR Fig.10(c) HAPPO 10M 完成（exit 0），final eval **+32.857** |
| 23:05:00 | 计划自动停止（deadline watchdog / 调度器 STOP_TS）；ICLR HASAC 按窗口实际步数保存 partial；随后导出最终数据、图与报告 |

资源实测：9 条 lane 并发（2 条 ICLR 20-thread + 7 条官方 12-thread）时 cgroup 平均 ~36–44/48 核、内存峰值 ~50 GiB/240 GiB、GPU 显存每卡 ~1.4–1.7 GiB；无 OOM/NaN；GPU 利用率 20–78% 随任务变化；训练吞吐由 CPU/JSBSim 与串行更新决定，单 run 不会因多卡变快，多卡收益来自多 lane 并行。

## 3. 完成情况与结果表

### 3.1 总表（算法 | 目标步数 | 实际步数 | seed | 最终回报 | 耗时 | 完成状态 | checkpoint 路径）

| 算法 | 目标步数 | 实际步数 | seed | 最终回报 | 耗时（实测 wall） | 完成状态 | checkpoint 路径 |
|---|---:|---:|---:|---:|---:|---|---|
| MAPPO (ICLR Fig10c) | 10,000,000 | 10,000,000 | 1 | +31.515 | 8.345 h（旧 campaign 2-way 并发） | completed (exit 0) | `experiments/iclr2024_lag_fig10c/checkpoints/mappo/step_10000000` |
| HAPPO (ICLR Fig10c) | 10,000,000 | 10,000,000 | 1 | +32.857 | 7.304 h（9-lane 并发） | completed (exit 0) | `runs/iclr_happo_s1_10m/checkpoints/step_10000000` |
| HASAC (ICLR Fig10c) | 10,000,000 | 5,200,000（最后评估点；实际训练至 23:05:30 略高于 5.2M 未落日志） | 1 | +34.385 | 9.41 h wall（profile 至 5.2M 评估 9.249 h） | **partial（5.2M / 10M = 52%，按 10h 窗口停止，非完整 10M）** | `runs/iclr_hasac_s1_10m/checkpoints/step_05200000` |
| HAPPO (LAG10 nw_hself) | 1,500,000 | 1,500,000 | 1 | −105.981 | 2.947 h | completed | `runs/lag10_happo_nw_hself/checkpoints/step_01500000` |
| HAPPO (LAG10 nw_self) | 1,500,000 | 1,500,000 | 1 | +15.831 | 2.121 h | completed | `runs/lag10_happo_nw_self/checkpoints/step_01500000` |
| HAPPO (LAG10 nw_vsbase) | 1,500,000 | 1,500,000 | 1 | +30.155 | 2.874 h | completed | `runs/lag10_happo_nw_vsbase/checkpoints/step_01500000` |
| HAPPO (LAG10 sm_hself) | 1,500,000 | 1,500,000 | 1 | +1238.163 | 3.178 h | completed | `runs/lag10_happo_sm_hself/checkpoints/step_01500000` |
| HAPPO (LAG10 sm_hvsbase) | 1,500,000 | 1,500,000 | 1 | +900.817 | 3.141 h | completed | `runs/lag10_happo_sm_hvsbase/checkpoints/step_01500000` |
| HASAC (LAG10 nw_hself) | 700,000 | 699,996 (+10K warmup) | 1 | +31.474 | 2.148 h | completed | `runs/lag10_hasac_nw_hself/checkpoints/step_00600000`（最后评估点） |
| HASAC (LAG10 nw_self) | 700,000 | 699,996 (+10K warmup) | 1 | +8.116 | 2.346 h | completed | `runs/lag10_hasac_nw_self/checkpoints/step_00600000` |
| HASAC (LAG10 nw_vsbase) | 2,000,000 | 1,999,992 (+10K warmup) | 1 | +30.455 | 5.522 h | completed | `runs/lag10_hasac_nw_vsbase/checkpoints/step_01920000`（最后评估点 1.93M logged =1.92M train） |
| HASAC (LAG10 sm_hself) | 700,000 | 699,996 (+10K warmup) | 1 | +641.055 | 2.524 h | completed | `runs/lag10_hasac_sm_hself/checkpoints/step_00600000` |
| HASAC (LAG10 sm_hvsbase) | 2,000,000 | 1,999,992 (+10K warmup) | 1 | +976.456 | 6.666 h | completed | `runs/lag10_hasac_sm_hvsbase/checkpoints/step_01920000` |

注：
- “最终回报”取最后一条评估记录；HASAC 700K/2M 最后评估点分别按协议在 logged step 610K/1.93M（含 10K warmup），训练循环实际跑完 699,996/1,999,992 env steps（`num_env_steps // 12` 取整）并 exit 0。
- checkpoint 为 monitor 在每个 eval 点的 `models/*.pt` 快照；HARL 同时保留每个 run 最新 `results/lag/.../models/`。全部快照合计约 309 MB，留在非易失磁盘，不提交 Git。

### 3.2 官方 LAG Table-1 十组结果与论文/历史对照

| 任务 | HAPPO 本次@1.5M | 论文@1.5M | HASAC 本次@610K | 论文@610K | HASAC 本次@2M/1.93M 最后点 |
|---|---:|---:|---:|---:|---:|
| NoWeapon HierarchySelfplay | −105.98 | 31.61 | 31.47 | 30.20 | 31.47 |
| NoWeapon Selfplay | +15.83 | −66.92 | 8.12 | 7.82 | 8.12 |
| NoWeapon vsBaseline | +30.15 | −96.68 | 31.11 | 29.38 | 30.46 |
| ShootMissile HierarchySelfplay | +1238.16 | 782.46 | 641.05 | 918.70 | 641.05 |
| ShootMissile HierarchyVsBaseline | +900.82 | 1090.17 | 396.47 | 468.34 | 976.46 |

- **HASAC**：5 个任务在 130K/250K/370K/490K/610K 的全部评估点与历史 2026-12-06 seed1 重算**逐位完全一致**（例如 nw_vsbase：130K 30.5486599、370K 28.0767876、610K 31.1110465；nw_hself 29.0089612/26.4135654/31.4735910）。这证明环境、配置、seed=1 与 HASAC 训练过程在同一代码下可逐位复现；与论文 Table 1 的 610K 差异为 +0.3~+1.7（NoWeapon 三任务）与 Shoot 的 −278/−72，与 2026-12-06 报告一致。2M 两个任务补跑了此前截断的官方完整预算：最后评估点（1.93M logged）分别 +30.46 与 +976.46，说明 vsBaseline Shoot 后期可达 ~+976。
- **HAPPO**：本次曲线与历史/论文不同（见 §5 代码差异：`act.py` MultiDiscrete 熵广播修复在官方 `entropy_coef=0.01` 下改变了熵项与梯度）。结果有好有坏：nw_self +15.83（论文−66.92、历史−28.11）、sm_hself +1238（论文782、历史418）；nw_hself −105.98（论文31.61、历史−16.24）；同时 nw_vsbase +30.15 与历史 +32.55 一致接近且远高于论文 −96.68（历史已有 seed1/seed2 证据；本次为修复熵后单 seed 再次复现）。单 seed 下不能据此排名。
- **ICLR Figure 10(c)**：三算法评估序列（新跑/旧跑）：
  - MAPPO（旧完成）：10M final **+31.515**；2M 后稳定 +28.5~+33.4。
  - HAPPO（新跑完成）：10M final **+32.857**；2M 后仍有 −159.6@2M 等大幅波动，最后回到 +32.86。
  - HASAC（新跑 partial）：200K/400K/600K 与旧 run 逐位一致（+29.121/+30.627/−68.263），至最后评估点 +34.385，整体在 +29~+36 区间；按 solo 估算完整 10M 需 12.49 h，本次窗口到 5.2M，未完成 10M，如实标 partial。

## 4. 训练时间成本

完整方法与所有任务/算法表格见 **`cost_report.md`**、`data/cost_predictions_all_lag.csv`、`data/training_cost_summary.csv` 与 `data/cost_probes_results.csv`。核心结论（1 GPU + 16 CPU 核口径）：
- 官方 LAG 10 组（seed1）实测并发 wall：HAPPO 2.12–3.18 h/任务；HASAC 2.15–6.67 h/任务（2M vsBaseline 为 5.52/6.67 h）；10 组合计 33.47 lane-h，在 9 lane/3 GPU 上 6.93 h 完成。探针预测（1 GPU/16 核）与实测同量级：HAPPO 约 2.60–3.87 h/task，HASAC 700K 约 2.03–2.63 h、2M 约 4.70–5.77 h。
- ICLR 10M 20-thread：HAPPO/MAPPO 约 **6.35–6.39 h**（solo benchmark），实测并发 7.30/8.35 h；HASAC 完整 10M 约 **12.49 h**（主进程串行瓶颈，换多卡不能缩短单 run），本次 10h 窗口只完成 52%（5.2M/10M）。
- 其余 canonical HARL LAG 任务（`1/heading`、1v1 vsBaseline 等 4 个任务 ×4 算法）完整训练预测约 **0.85–2.34 h/task**（见 `cost_report.md` §4）。
- 18 个 upstream LAG 训练配置中 9 个任务 ×4 算法成功探针测算（含 `lag.yaml` 官方注释全部 6 个任务选项），另 9 个 1v1 Selfplay/Shoot 配置为 upstream HARL 不兼容（见 `failures.md` F-UPSTREAM-1V1）。

## 5. 代码差异、失败与限制

1. **`act.py` 熵广播修复对官方 LAG HAPPO 的影响**：`harl/models/base/act.py` 修复 MultiDiscrete 熵 `(B,1)` 广播 bug；ICLR MAPPO/HAPPO 配置 `entropy_coef=0`，修复前后 1-iteration 参数逐元素一致（maxdiff 0）；但官方 LAG 仓库 HAPPO 配置 `entropy_coef=0.01`，修复会改变训练（正确熵），因此本次 HAPPO 官方 LAG10 曲线相对历史/论文是“修复版”轨迹；HASAC 不经过该分支且完全复现历史。历史 2026-12-06（bug 版）结果仍保存在 `experiments/2026-12-06/`。
2. **上一轮 ICLR 进程在 12:48 被容器/资源调整终止**：MAPPO 已完成10M安全；旧 HASAC 4.8M partial 与 HAPPO 0.4M 保留；旧 HASAC 无 optimizer/replay/alpha/RNG/步数，不可无损续训。本 campaign 重跑了新 HASAC（到 23:05 约 5.2M）与 HAPPO（完成10M）。
3. **上游不支持任务**：1v1 Selfplay/HierarchySelfplay（`SingleCombatEnv` 无 `share_observation_space`、返回契约不匹配）与 1v1 ShootMissile（`Tuple` 动作空间 HARL 不支持）共 9 个任务×4 算法探针失败，日志在 `runs_cost/`。
4. **HASAC 评估波动**：确定性评估 20/40 回合是同一条轨迹重复；新/旧 ICLR HASAC 均出现 −68.26@600K、−267@1.2M、−383@1.4M 后恢复（旧 run），是单轨迹确定性评估下的暂时低谷，不是训练 NaN；训练曲线解读需结合连续点。
5. **单 seed**：全部实验 seed=1；不能声称统计显著性；论文 LAG Table 1 是单 seed 报告但 ICLR Figure 10(c) 为 ≥4 seeds 均值+阴影，本次无跨 seed 方差。
6. **checkpoint 限制**：HARL 仅保存 actor/critic（HASAC 含 target critics），不保存 optimizer/replay buffer/alpha/log_alpha/RNG/步数；GPU 上 ValueNorm state_dict 为空（F-VALUENORM-SAVE）；不能把仅权重视为无损续训。
7. **ICLR HASAC 未完成 10M**：窗口内到达 5,200,000（最后评估点；实际训练至 23:05:30 略高于 5.2M 未落日志），按完整成本需 ~12.5h（延长 ~3h 可完成）；当前 partial 曲线止于最后真实评估点，未插值/填充。

## 6. 交付文件

- 结果/进度：`progress.md`、`data/training_cost_summary.csv`、`data/all_curves.csv`、`data/cost_predictions_all_lag.csv`、`data/cost_probes_results.csv`、`data/live_status.csv`、`data/system_monitor.csv`
- 图表：`figures/iclr_fig10c_reproduction.{png,pdf}`、`iclr_old_hasac_partial.{png,pdf}`、`lag10_happo_curves.{png,pdf}`、`lag10_hasac_curves.{png,pdf}`、`cost_prediction_heatmap.{png,pdf}`、`cost_prediction_1p5M.{png,pdf}`、`official_lag10_walltime.{png,pdf}`
- 配置/清单：`configs/official/*.json`（官方原件副本）、`configs/iclr/*`、`configs/cost_probe/*`、`configs/canonical_full/*`、`manifests/*.csv`
- 日志/checkpoint：`runs/<exp_id>/`（launch.log/stdout.log/profile.jsonl/exit_code/results/checkpoints）、`runs_cost/<probe_id>/`
- 脚本：`scripts/run_one.sh`、`launch_lanes*.py`、`monitor_campaign.py`、`run_cost_probes.py`、`collect_results.py`、`make_figures.py`、`deadline_watchdog.py`
- 报告：`README.md`、`cost_report.md`、`failures.md`、本文件。

## 7. 下一步建议

1. 若允许延长约 3 h：在专用 GPU 上从当前 HASAC checkpoint 仅作**标明非严格**的热启动无法无损续训；严格 10M 需从头重跑（单 GPU 12.5h）。预算允许时优先补完 HASAC seed1 严格 10M，并补 MAPPO/HAPPO seed2/3 以满足 ICLR 论文多 seed 阴影。
2. 若要严格复现 LAG 论文 HAPPO 数值：需决定采用官方原始 bug 代码还是修复版熵；历史 2026-12-06 用官方 bug 代码已完整保存 10 组 seed1，可与本次修复版对照。
3. 扩展到 canonical 剩余任务：使用 `configs/canonical_full/` 在空余 5 lane 上运行约 1–2 h 即可完成 SingleControl/1v1 vsBaseline 的完整曲线。
