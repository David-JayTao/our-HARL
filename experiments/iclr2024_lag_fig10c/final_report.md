# 最终报告：ICLR 2024 HASAC Figure 10(c) 复现（LAG Cooperative Non-weapon）

> 状态：**已归档（部分完成）**。本目录记录 2026-12-17 03:31–12:48 CST 的第一阶段 campaign；
> 12:48 容器从 1 GPU/16 核热扩容到 3 GPU/48 核时旧进程全部被环境终止。
> 后续在 3 卡环境重跑的部分见 sibling campaign
> [`../2026-12-17_lag_all/final_report.md`](../2026-12-17_lag_all/final_report.md)
> 与 [`../2026-12-17_lag_all/figures/iclr_fig10c_reproduction.png`](../2026-12-17_lag_all/figures/iclr_fig10c_reproduction.png)。

## 1. 目标

在 HARL 上复现 ICLR 2024 *Maximum Entropy Heterogeneous-Agent Reinforcement Learning*
Figure 10(c)：LAG Cooperative Non-weapon（2 agents，`MultipleCombat` / `2v2/NoWeapon/vsBaseline`），
MAPPO / HAPPO / HASAC 各 10,000,000 env steps，seed=1。严格依据官方 HARL 配置、
论文超参数表与 issue #26，配置/审计见 `configs/`、`hyperparameter_audit.md`。

## 2. 执行过程与中止

- 03:31 CST：campaign 启动（1×RTX 4090D、cgroup 16 核）。
- 03:52–04:00：完成超参数审计、配置生成、smoke test 与吞吐基准（`hardware_benchmark.md`）。
- 04:00 起：MAPPO 与 HASAC 正式训练；MAPPO 于 12:24:26 完成 10M（exit 0）。
- 12:26：HAPPO 接力启动（修复了 `exit_code` 解析 bug，见 `failures.md` F-STAGER-RC）。
- **12:48**：容器热扩容（3 GPU / 48 核）导致旧训练、monitor、watchdog 进程全部消失。
  旧 HASAC 无 optimizer/replay buffer/alpha/RNG/步数保存，不能无损续训；旧结果与日志原样保留于本目录。
- 13:41–23:05：新 campaign `../2026-12-17_lag_all/` 重跑 HAPPO 10M（完成）与 HASAC 10M
  （窗口内到 5.2M partial），并完成官方 LAG Table-1 10 组与成本预测。

## 3. 完成情况表

| 算法 | 目标步数 | 本目录旧 campaign 实际步数 | seed | 最终回报 | 耗时 | 完成状态 | checkpoint 路径 |
|---|---:|---:|---:|---:|---:|---|---|
| MAPPO | 10,000,000 | 10,000,000 | 1 | +31.515 | 8.345 h（2-way 并发） | **completed (exit 0)** | `experiments/iclr2024_lag_fig10c/checkpoints/mappo/step_10000000` |
| HAPPO | 10,000,000 | 400,000 | 1 | —（未到 eval） | 0.36 h | 本目录 partial；新 campaign 重跑完成 10M，final **+32.857**（wall 7.306 h） | `../2026-12-17_lag_all/runs/iclr_happo_s1_10m/checkpoints/step_10000000` |
| HASAC | 10,000,000 | 4,800,000 | 1 | +34.825 @4.8M | 8.67 h（profile 至 4.8M） | 本目录 partial (48%)；新 campaign 重跑到 **5,200,000**，final **+34.385 @5.2M**，wall 9.40 h（至 23:05:14 停止；profile 至 5.2M 9.249 h），未达 10M | 旧：`experiments/iclr2024_lag_fig10c/checkpoints/hasac/step_04800000`；新：`../2026-12-17_lag_all/runs/iclr_hasac_s1_10m/checkpoints/step_05200000` |

## 4. 结果分析与论文趋势对比

- **MAPPO**：完整 10M；2M 后稳定在 +28.5~+33.4，最终 +31.515。
- **HAPPO**：新 campaign 完整 10M；2M 后仍有大幅波动（如 −159.6@2M），最终回到 +32.857。
- **HASAC**：旧 run 到 4.8M；新 run 与旧 run 在 200K–4.8M 全部 24 个重叠评估点逐位一致
  （含 +29.121@200K、+30.627@400K、−68.263@600K、−267.33@1.2M、−382.77@1.4M，1.6M 均恢复 +32.96），
  说明环境、seed=1 与确定性评估可复现；新 run 最后评估 +34.385@5.2M。
  但两者均未完成严格 10M，不能作为 Figure 10(c) 的完整复现；低谷为确定性单轨迹评估波动，非 NaN。详见
  `../2026-12-17_lag_all/final_report.md`。

## 5. 限制、配置差异与严格复现判断

- **严格复现结论：未完成**（MAPPO 10M 完成；HAPPO 在新 campaign 完成 10M；HASAC 在新旧
  campaign 均止步 partial，未达 10M）。单 seed=1，不能声称统计显著性。
- `harl/models/base/act.py` MultiDiscrete 熵广播修复在 `entropy_coef=0` 的 ICLR 配置下不影响数值
  （1-iteration 参数逐位一致），但影响官方 LAG HAPPO `entropy_coef=0.01`（见新 campaign 报告）。
- HASAC ICLR 超参数按论文域表/官方 tuned_configs 取 `use_huber_loss=False, use_valuenorm=False`，
  审计与更正见 `hyperparameter_audit.md`。
- HARL checkpoint 不含 optimizer/replay buffer/alpha/RNG/步数；GPU ValueNorm `state_dict` 为空，
  仅权重不能无损续训（`failures.md`）。
- 本目录 `logs/`、`checkpoints/`、`reference/`（论文 PDF/抽图）与 HARL run 目录属于大体积原始
  证据，保留在服务器磁盘，不提交 Git；Git 收录审计文档、配置、脚本与新 campaign 汇总数据/图。

## 6. 交付物与可复现命令

- 本目录：`README.md`、`experimental_protocol.md`、`hyperparameter_audit.md`、
  `hardware_benchmark.md`、`reproduction_results.md`、`failures.md`、`commands.sh`、`configs/`、`scripts/`。
- 最终真实曲线/CSV/图/总报告：见 `../2026-12-17_lag_all/`，特别是
  `final_report.md`、`data/all_curves.csv`、`figures/iclr_fig10c_reproduction.{png,pdf}`。

## 7. 下一步计划

1. 若需严格完成 ICLR Figure 10(c) HASAC 10M：从头训练 seed=1 约需 12.5 h（solo 预算预测），
   不能从现有 partial checkpoint 无损续训。
2. 如需跨 seed 阴影：补 MAPPO/HAPPO/HASAC seed 2/3。
3. 新的 run 应与本旧 campaign 分开目录，避免覆盖旧 partial 结果。
