# 训练时间成本报告（2026-12-17 All-LAG Campaign）

目标：记录每个已复现实验的实测训练 wall time，并给出所有 HARL LAG 训练任务实验在
**1 GPU + 16 CPU 核**（当前服务器 3 GPU/48 核中单卡对应 CPU 配额）资源条件下的完整训练时间成本预测。

## 1. 口径与公式

- **实测 wall time**：`runs/<exp_id>/launch.log` 的 `start`→`end`（campaign 最多 9 lane 并行 = 2 ICLR + 7 LAG、3 GPU/48 核环境；含启动、评估与收尾；HASAC 含最后评估点后继续训练到预算的约 0.4–0.6 h）。
- **1 GPU/16 核预测**：`T_total = budget / measured_probe_rate_fps / 3600 + N_eval × eval_time_est_s / 3600`。
  - 探针速率来自 `data/cost_probes_results.csv`：每任务 12 rollout threads、torch_threads=2、seed=1；PPO 共跑 5 iter=6,000 步，取后 4 个 iter=4,800 步 steady 区间；HASAC 总预算 200 loop（10K warmup 后），取后 100 loop=1,200 步 steady 区间。探针期间 7 条主训练 lane 并行运行（整个 campaign 最多 9 lane），故为偏保守估计（±20–30%）。
  - eval 次数：PPO 每 30,000 env steps 一次（1.5M → 50 次）；HASAC 每 120,000 env steps 一次（700K→5 次，2M→16 次）；eval 单次耗时取本次完整 run 实测均值：HAPPO 52.66 s、MAPPO 71.97 s、HAA2C 暂按 HAPPO 同协议 52.66 s、HASAC 80.44 s（排除旧环境旧 HASAC partial 的 106.85 s）。
  - ICLR 10M 预测（§3）使用旧 solo benchmark 的 eval 耗时（MAPPO 63.67 s / HAPPO 63.38 s / HASAC 67.40 s，见 `../iclr2024_lag_fig10c/hardware_benchmark.md`），与官方 LAG 的完整 run 均值口径不同，因此可复现 6.35/6.39/12.49 h。
- 官方 LAG 10 组使用 LAG 仓库原始 `config.json` 的预算（HAPPO 1.5M；HASAC 700K/2M），只通过 CLI 设置 `torch_threads=2`（性能适配）。

## 2. 官方 LAG Table-1 十组实验（seed=1，全部完成）

| 算法 | 任务 | 目标步数 | 实际步数 | 最后评估回报 | 实测wall(h,并发) | 1GPU/16核预测(h) | 状态 |
|---|---|---:|---:|---:|---:|---:|---|
| HAPPO | nw_hself | 1500000 | 1500000 | -105.981 | 2.948 | 2.7 | completed (exit 0) |
| HAPPO | nw_self | 1500000 | 1500000 | 15.831 | 2.122 | 2.914 | completed (exit 0) |
| HAPPO | nw_vsbase | 1500000 | 1500000 | 30.155 | 2.875 | 2.596 | completed (exit 0) |
| HAPPO | sm_hself | 1500000 | 1500000 | 1238.163 | 3.179 | 3.871 | completed (exit 0) |
| HAPPO | sm_hvsbase | 1500000 | 1500000 | 900.817 | 3.143 | 3.292 | completed (exit 0) |
| HASAC | nw_hself | 700000 | 699996 | 31.474 | 2.524 | 2.03 | completed (exit 0) |
| HASAC | nw_self | 700000 | 699996 | 8.116 | 2.798 | 2.605 | completed (exit 0) |
| HASAC | nw_vsbase | 2000000 | 1999992 | 30.455 | 5.744 | 4.695 | completed (exit 0) |
| HASAC | sm_hself | 700000 | 699996 | 641.055 | 3.004 | 2.627 | completed (exit 0) |
| HASAC | sm_hvsbase | 2000000 | 1999992 | 976.456 | 6.922 | 5.773 | completed (exit 0) |

- 说明：HASAC 700K/2M 因循环数取整实际训练环境步为 699,996 / 1,999,992（另加 10,000 warmup steps），最后评估点按协议在 610K/1.93M logged step；HAPPO 50 个评估点到 1.5M。
- **实测总 wall（并发）**：HAPPO 5 任务合计 14.27 h（单任务 2.12–3.18 h）；HASAC 5 任务合计 20.99 h（单任务 2.52–6.92 h）；10 组合计 35.26 lane-hours，在 9 条 lane/3 GPU/48 核上 13:41:01→20:36:19（6.92 h）全部完成。HASAC 的 wall 含最后一次评估后继续训练到预算的约 0.4–0.6 h。

### 2.1 与官方论文/历史复算的对照（最后评估点）

| 任务 | HAPPO 本次@1.5M | 论文@1.5M | HASAC 本次@610K | 论文@610K | HASAC 本次@2M/1.93M最后点 |
|---|---:|---:|---:|---:|---:|
| nw_hself | -105.98 | 31.61 | 31.47 | 30.2 | 31.47 |
| nw_self | 15.83 | -66.92 | 8.12 | 7.82 | 8.12 |
| nw_vsbase | 30.15 | -96.68 | 31.11 | 29.38 | 30.46 |
| sm_hself | 1238.16 | 782.46 | 641.05 | 918.7 | 641.05 |
| sm_hvsbase | 900.82 | 1090.17 | 396.47 | 468.34 | 976.46 |

- HASAC 五任务的 130K/250K/370K/490K/610K 评估点与历史 2026-12-06 seed1 重算逐位一致；HAPPO 本次曲线与历史不同（见 §5 的代码差异说明）。

## 3. ICLR 2024 Figure 10(c)（2v2/NoWeapon/vsBaseline，10M steps，seed=1）

| 算法 | 目标步数 | 实际记录步数 | 最后评估回报 | 实测wall(h,并发) | 1GPU/16核预测(h) | 状态 |
|---|---:|---:|---:|---:|---:|---|
| MAPPO | 10,000,000 | 10,000,000 | 31.515 | 8.345（旧campaign并发2-way） | 6.35（solo benchmark 463.2fps +20 eval） | completed (exit 0) |
| HAPPO | 10,000,000 | 10,000,000 | 32.857 | 7.306（本次9-lane并发） | 6.39（solo benchmark 459.7fps +20 eval） | completed (exit 0) |
| HASAC | 10,000,000 | 5,200,000（最后评估点；23:05:14停止） | 34.385@5.2M | 9.40（13:41:01→23:05:14 停止 wall；profile至5.2M评估=9.249） | 12.49（solo benchmark 240.5fps +50 eval） | partial（5.2M/10M=52%，非完整） |

- 结论：HAPPO 实测 7.31 h；MAPPO 旧跑 8.35 h（旧环境2路并发），solo benchmark 预测约6.35 h；HASAC solo 预测 12.49 h（理论 10h 可完成约 80%），但本次 9 lane 并发下 9.25 h 实际到 5.2M/10M（52%，平均 156.2 steps/s；按此并发速率满 10M 约需 17.8 h），到 23:05:14 停止时 wall 9.40 h。

## 4. 所有 HARL LAG 任务配置 × 支持算法的成本预测

- 官方 `lag.yaml` 注释中 6 个 canonical 任务选项全部成功测算；upstream 18 个训练任务配置中 **9 个支持**（×4 算法 = 36 组成功；含 5 个官方 LAG 论文任务、1/heading 与 3 个 1v1 vsBaseline），其余 9 个 1v1 Selfplay/ShootMissile 配置不兼容（×4 = 36 组失败，详见 `failures.md`）。
- 完整 36 行预测见 `data/cost_predictions_all_lag.csv`（列含 measured_rate_fps、pure_hours_per_1M、pure_hours_700k/1.5M/2M/10M、predicted_total_hours_1gpu16c）。

### 4.1 剩余 canonical 任务（尚未全量训练，仅探针预测）

| 任务 | 算法 | 探针速率(steps/s) | 预算 | 纯训练(h) | eval估计(h) | 1GPU/16核总预测(h) |
|---|---|---:|---:|---:|---:|---:|
| 1/heading | MAPPO | 621.6 | 1500000 | 0.67 | 1.0 | 1.67 |
| 1/heading | HAPPO | 681.2 | 1500000 | 0.612 | 0.731 | 1.343 |
| 1/heading | HAA2C | 702.8 | 1500000 | 0.593 | 0.731 | 1.324 |
| 1/heading | HASAC | 262.1 | 700000 | 0.742 | 0.112 | 0.854 |
| 1v1/NoWeapon/vsBaseline | MAPPO | 392.9 | 1500000 | 1.06 | 1.0 | 2.06 |
| 1v1/NoWeapon/vsBaseline | HAPPO | 393.4 | 1500000 | 1.059 | 0.731 | 1.791 |
| 1v1/NoWeapon/vsBaseline | HAA2C | 358.6 | 1500000 | 1.162 | 0.731 | 1.893 |
| 1v1/NoWeapon/vsBaseline | HASAC | 215.0 | 700000 | 0.904 | 0.112 | 1.016 |
| 1v1/DodgeMissile/vsBaseline | MAPPO | 312.1 | 1500000 | 1.335 | 1.0 | 2.335 |
| 1v1/DodgeMissile/vsBaseline | HAPPO | 290.0 | 1500000 | 1.437 | 0.731 | 2.168 |
| 1v1/DodgeMissile/vsBaseline | HAA2C | 307.2 | 1500000 | 1.356 | 0.731 | 2.088 |
| 1v1/DodgeMissile/vsBaseline | HASAC | 183.1 | 700000 | 1.062 | 0.112 | 1.174 |
| 1v1/DodgeMissile/HierarchyVsBaseline | MAPPO | 314.6 | 1500000 | 1.324 | 1.0 | 2.324 |
| 1v1/DodgeMissile/HierarchyVsBaseline | HAPPO | 325.7 | 1500000 | 1.279 | 0.731 | 2.011 |
| 1v1/DodgeMissile/HierarchyVsBaseline | HAA2C | 331.5 | 1500000 | 1.257 | 0.731 | 1.988 |
| 1v1/DodgeMissile/HierarchyVsBaseline | HASAC | 176.5 | 700000 | 1.102 | 0.112 | 1.214 |

### 4.2 官方 5 任务 × 其余支持算法（含已完整复现的 HAPPO/HASAC 与 MAPPO/HAA2C 预测）

| 任务 | 算法 | 探针速率(steps/s) | 预算 | 1GPU/16核总预测(h) | 本次实测wall(h,并发) |
|---|---|---:|---:|---:|---:|
| nw_hself | MAPPO | 207.3 | 1500000 | 3.01 |  |
| nw_hself | HAPPO | 211.7 | 1500000 | 2.7 | 2.948 |
| nw_hself | HAA2C | 203.1 | 1500000 | 2.783 |  |
| nw_hself | HASAC | 101.4 | 700000 | 2.03 | 2.524 |
| nw_self | MAPPO | 188.0 | 1500000 | 3.216 |  |
| nw_self | HAPPO | 190.9 | 1500000 | 2.914 | 2.122 |
| nw_self | HAA2C | 197.4 | 1500000 | 2.842 |  |
| nw_self | HASAC | 78.0 | 700000 | 2.605 | 2.798 |
| nw_vsbase | MAPPO | 228.8 | 1500000 | 2.821 |  |
| nw_vsbase | HAPPO | 223.5 | 1500000 | 2.596 | 2.875 |
| nw_vsbase | HAA2C | 245.0 | 1500000 | 2.432 |  |
| nw_vsbase | HASAC | 128.1 | 2000000 | 4.695 | 5.744 |
| sm_hself | MAPPO | 143.2 | 1500000 | 3.909 |  |
| sm_hself | HAPPO | 132.7 | 1500000 | 3.871 | 3.179 |
| sm_hself | HAA2C | 134.9 | 1500000 | 3.82 |  |
| sm_hself | HASAC | 77.3 | 700000 | 2.627 | 3.004 |
| sm_hvsbase | MAPPO | 161.4 | 1500000 | 3.581 |  |
| sm_hvsbase | HAPPO | 162.7 | 1500000 | 3.292 | 3.143 |
| sm_hvsbase | HAA2C | 157.9 | 1500000 | 3.37 |  |
| sm_hvsbase | HASAC | 102.6 | 2000000 | 5.773 | 6.922 |

### 4.3 图表
- `figures/cost_prediction_heatmap.{png,pdf}`：9×4 矩阵（36 个成功任务×算法组合）纯训练小时/1M 步；
- `figures/cost_prediction_1p5M.{png,pdf}`：1.5M 预算纯训练小时分布；
- `figures/official_lag10_walltime.{png,pdf}`：官方10组并发实测 wall time 柱状图。

## 5. 成本结论与局限
- **1GPU/16核资源下的完整训练成本**（预测/实测）：
  - HAPPO 1.5M（5 个 LAG 任务）：约 **2.1–3.5 h/task**（探针预测 2.6–3.9 h，实测并发 2.12–3.18 h）；
  - HASAC 700K：约 **2.0–2.6 h/task**；HASAC 2M：约 **4.7–5.8 h/task**（实测并发 5.74–6.92 h）；
  - ICLR 20-thread 10M：HAPPO/MAPPO 约 **6.35–6.39 h**，HASAC 约 **12.49 h**（单 run 不能跨 GPU 线性加速）；
  - SingleControl/1v1 canonical 任务（12 rollout threads，默认 HARL 超参）：约 **0.85–2.34 h/task**。
- **局限**：探针在 7 条主训练 lane 并行时测得（全 campaign 最多 9 lane），速率可能比完全空闲低 10–30%；HASAC 的 actor/train 串行主进程是单 run 瓶颈，增加 GPU 数量不会缩短单任务 wall time，只提高多实验吞吐；eval 单次耗时依赖任务回合长度，预测 eval 开销为均值估计。
- **HAPPO 与历史/论文差异说明**：官方 LAG 仓库 HAPPO 配置 `entropy_coef=0.01`，本次使用仓库已修复的 `harl/models/base/act.py`（修正 MultiDiscrete 熵广播）；历史 2026-12-06 与论文官方代码保留原广播 bug，因此 HAPPO 曲线不同；HASAC 不经过该分支，故 HASAC 曲线与历史逐位一致。详见 `failures.md`。

