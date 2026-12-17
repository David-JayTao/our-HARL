# 2026-12-17 All-LAG Reproduction & Training-Cost Campaign

日期：2026-12-17；开始：~13:41 CST；计划停止/归档开始：23:05 CST（约 10h 窗口）。
资源：3 × RTX 4090 D（24 GB）、cgroup 48 核、240 GiB 内存（容器热扩容后）。
所有实验 seed=1。

## 目标

1. 完成 HARL/LAG 相关训练实验（1 seed）：
   - 当前 ICLR 2024 HASAC Figure 10(c) 任务（`2v2/NoWeapon/vsBaseline`，10M env steps）：
     MAPPO 已于 12:24 CST 完成 10M（旧 campaign `experiments/iclr2024_lag_fig10c/`）；
     本次重跑 HAPPO（10M）与 HASAC（10M，时间窗口内按实际步数记录 partial）。
   - 官方 LAG 仓库/论文的 10 组训练实验 seed=1（5 任务 × HAPPO/HASAC；完整官方预算：
     HAPPO 1.5M；HASAC 700K（3 个任务）/2M（两个 vsBaseline 任务））。
     每个 run 到达 `num_env_steps` 即退出并记录完整训练 wall time。
2. 覆盖 HARL 官方所有 LAG 训练任务配置（18 个 upstream `lag.yaml` 配置）×
   支持动作空间（MultiDiscrete）的 4 种 HARL 算法（MAPPO/HAPPO/HAA2C/HASAC）
   = 72 组短时成本探针，测量吞吐并外推完整训练时间成本（以 1 GPU + 16 CPU 核
   的资源配比为基准，同时记录当前并发实测与单算法基准）。
3. 输出真实学习曲线、完成情况、训练时间成本表与最终报告；不插值伪造。

## 目录

- `configs/official/`: 官方 LAG 仓库 10 份原始 config.json 副本（SHA256 见 manifest）
- `configs/iclr/`: ICLR Fig.10(c) 3 算法配置副本
- `configs/cost_probe/`: 18×4 短时成本探针配置（由 HARL 默认 LAG 配置生成）
- `configs/campaign_plan_v2.json`: 7 lanes 调度计划（并行 ICLR + 5 官方 LAG lanes + 1 短任务 lane）
- `manifests/experiments.csv`, `manifests/cost_probes.csv`, `manifests/lag_task_catalog.csv`
- `scripts/run_one.sh`, `scripts/launch_lanes2.py`, `scripts/monitor_campaign.py`,
  `scripts/run_cost_probes.py`, `scripts/deadline_watchdog.py`
- `runs/<exp_id>/`: launch.log, stdout.log, profile.jsonl, exit_code, results/（config/progress/models）
- `runs_cost/<probe_id>/`: 成本探针日志
- `data/`: live_status.csv, system_monitor.csv, cost_probes_results.csv（待生成）, summary/cost预测（待生成）
- `figures/`: 结果曲线与成本图（待生成）
- `progress.md`: 每 30 s 自动更新
- 旧 ICLR campaign 保留在 `experiments/iclr2024_lag_fig10c/`（含 MAPPO 10M 与旧 HASAC 4.8M partial）。
