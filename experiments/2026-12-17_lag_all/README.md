# 2026-12-17 All-LAG 复现与训练成本 Campaign

日期：2026-12-17；训练窗口：13:41–23:05 CST（3 × RTX 4090 D / 48 CPU 核 / 240 GiB）；
停止与归档：23:05 CST。全部实验 **seed=1**，不插值、不伪造缺失区间。

## 结果总览

| 实验组 | 完成情况 | 关键结果 |
|---|---|---|
| 官方 LAG Table-1（5 任务 × HAPPO/HASAC，10 组） | **10/10 completed (exit 0)**，均达官方预算 | 合计 35.26 lane-hours（HAPPO 14.27 + HASAC 20.99），9 lane 并发 13:41→20:36 6.92 h 完成；详见下表 |
| ICLR 2024 Fig.10(c) MAPPO（`2v2/NoWeapon/vsBaseline`，10M） | **completed (exit 0)**（旧 campaign，`experiments/iclr2024_lag_fig10c/`） | final eval **+31.515**，实测 8.345 h |
| ICLR 2024 Fig.10(c) HAPPO（10M） | **completed (exit 0)**（本 campaign 重跑） | final eval **+32.857**，实测 7.306 h |
| ICLR 2024 Fig.10(c) HASAC（10M） | **partial：5,200,000 / 10,000,000 步（52%）**，23:05 按窗口停止 | 最后真实评估 **+34.385 @ 5.2M**，26 次评估，wall 9.40 h（至 23:05:14；profile 至 5.2M 9.249 h）；非完整 10M |
| 训练成本探针（18 个 upstream LAG 任务配置 × 4 算法） | 72 组中 **36 成功、36 上游不兼容失败** | 成功覆盖 `lag.yaml` 全部 6 个 canonical 任务选项；失败记录见 `failures.md` |
| 成本预测（1 GPU + 16 CPU 核口径） | 36 行完整任务预测 | HAPPO 1.5M 约 2.60–3.87 h，HASAC 700K 约 2.03–2.63 h、2M 约 4.70–5.77 h；ICLR 10M MAPPO/HAPPO 约 6.35/6.39 h，HASAC 约 12.49 h |

### 官方 LAG Table-1（seed=1，最终评估点）

| 任务 | HAPPO@1.5M | 实测 wall (h) | HASAC 最后评估点 | 实际步数 | 实测 wall (h) |
|---|---:|---:|---:|---:|---:|
| 2v2/NoWeapon/HierarchySelfplay | −105.981 | 2.948 | +31.474 | 699,996 | 2.524 |
| 2v2/NoWeapon/Selfplay | +15.831 | 2.122 | +8.116 | 699,996 | 2.798 |
| 2v2/NoWeapon/vsBaseline | +30.155 | 2.875 | +30.455 | 1,999,992 | 5.744 |
| 2v2/ShootMissile/HierarchySelfplay | +1238.163 | 3.179 | +641.055 | 699,996 | 3.004 |
| 2v2/ShootMissile/HierarchyVsBaseline | +900.817 | 3.143 | +976.456 | 1,999,992 | 6.922 |

注：HASAC 700K/2M 因循环步长取整实际执行 699,996 / 1,999,992 train steps（另加 10K warmup），
最后日志评估点在 610K / 1.93M logged step（对应 600K / 1.92M train steps）；全部 exit 0。
ICLR HASAC partial 的 “5,200,000 步” 是对齐后的 train step（harness logged 5.21M），
最后真实评估 +34.385。实测 wall 取自 `launch.log` 的 `start`→`end`（含启动/评估/收尾），
HASAC 还含最后一次评估后继续训练到预算的约 0.4–0.6 h，因此明显大于 profile 到最后评估的 elapsed。

## 图表

### ICLR 2024 Figure 10(c) 复现曲线

![ICLR 2024 Figure 10(c) reproduction](figures/iclr_fig10c_reproduction.png)

MAPPO（旧 campaign 10M 完成）与 HAPPO（本 campaign 10M 完成）为完整曲线；HASAC 为本 campaign
实际跑到 5.2M 的 partial 曲线，未外推。200K–4.8M 全部 24 个重叠评估点与旧 HASAC run 逐位一致
（含 600K/1.2M/1.4M 低谷与 1.6M 恢复 +32.96）。

### 官方 LAG Table-1 学习曲线

HAPPO 五任务（本次修复 `act.py` MultiDiscrete 熵广播后的官方配置 `entropy_coef=0.01` 轨迹）：

![LAG10 HAPPO curves](figures/lag10_happo_curves.png)

HASAC 五任务（与历史 2026-12-06 seed1 重叠评估点逐位一致）：

![LAG10 HASAC curves](figures/lag10_hasac_curves.png)

### 训练成本

![Cost prediction heatmap](figures/cost_prediction_heatmap.png)

![Official LAG10 walltime](figures/official_lag10_walltime.png)

其余图：`figures/cost_prediction_1p5M.{png,pdf}`、`figures/iclr_old_hasac_partial.{png,pdf}`，
以及上述各图的 PDF 版本。

## 报告与数据

- 最终报告：[final_report.md](final_report.md)（过程、完整结果表、代码差异、限制、下一步）
- 成本报告：[cost_report.md](cost_report.md)（实测 wall + 1 GPU/16 核成本预测公式与全表）
- 失败/限制记录：[failures.md](failures.md)（upstream 1v1 不兼容、旧 campaign 中断、熵修复偏差等）
- 实时进度存档：[progress.md](progress.md)
- 真实曲线数据：[data/all_curves.csv](data/all_curves.csv)
- 运行汇总：[data/training_cost_summary.csv](data/training_cost_summary.csv)
- 成本探针结果：[data/cost_probes_results.csv](data/cost_probes_results.csv)
- 全任务成本预测：[data/cost_predictions_all_lag.csv](data/cost_predictions_all_lag.csv)
- 实验/配置/归档清单：[manifests/experiments.csv](manifests/experiments.csv)、
  [manifests/ARCHIVE_MANIFEST.csv](manifests/ARCHIVE_MANIFEST.csv)、
  [manifests/cost_probes.csv](manifests/cost_probes.csv)、
  [manifests/lag_task_catalog.csv](manifests/lag_task_catalog.csv)。
  `ARCHIVE_MANIFEST.csv` 逐文件覆盖本 campaign 与旧 ICLR campaign（共 2,965 个文件；
  排除临时 `*.pid`/`monitor_state.json` 与无长期归档价值的 TensorBoard `events.out.tfevents.*`），
  `in_place` 表示已提交 Git，`kept_on_server` 表示原始大数据保留在服务器磁盘，
  每行记录 `original_path` / `archive_path` / `bytes` / `sha256_16` / `status`。

## 目录

- `configs/official/`：官方 LAG 仓库 10 份原始 `config.json` 副本（SHA256 见 manifest）
- `configs/iclr/`：ICLR Fig.10(c) 3 算法配置副本
- `configs/cost_probe/`：18×4 短时成本探针配置
- `configs/canonical_full/`：其余 canonical 任务全量配置（已准备，未在本窗口运行）
- `manifests/`：实验清单、探针清单、状态快照与归档清单
- `scripts/`：启动、调度、监控、成本探针、汇总、绘图与截止收尾脚本
- `data/`、`figures/`：已提交的真实 CSV 数据与 PNG/PDF 图
- `runs/<exp_id>/`：launch.log、stdout.log、profile.jsonl、exit_code、HARL results/ 与 checkpoint 快照
- `runs_cost/<probe_id>/`：成本探针日志
- 旧 ICLR campaign：`../iclr2024_lag_fig10c/`（保留旧 MAPPO 10M、旧 HASAC 4.8M partial、
  旧 HAPPO 0.4M partial（无 eval/checkpoint））

**Git 与服务器边界**：`runs/`、`runs_cost/`、checkpoints、逐 run 日志和论文 reference 文件体积较大，
留在服务器磁盘（`kept_on_server`，路径/统计见 `manifests/ARCHIVE_MANIFEST.csv`），不提交 Git；
Git 仅保存配置、报告、CSV、图、脚本与清单。

## 重要限制

1. **单 seed=1**：只能描述单次轨迹，不能声称统计显著；ICLR Figure 10(c) 论文阴影为 ≥4 seeds。
2. **HAPPO 代码差异**：`harl/models/base/act.py` 修复 MultiDiscrete 熵广播后，在官方 LAG HAPPO
   `entropy_coef=0.01` 下改变训练轨迹，因此官方 LAG HAPPO 数值与论文/历史 bug 版不同；
   HASAC 不经过该分支，复现逐位一致。历史 bug 版结果保留在 `experiments/2026-12-06/`。
3. **ICLR HASAC 未完成 10M**：只到 5.2M（52%），按完整成本约 12.5 h，10 h 窗口内无法从头完成；
   状态严格标为 partial，不补点、不外推。
4. **上游 1v1 配置限制**：9 个 upstream 1v1 Selfplay/ShootMissile 配置因 HARL 不支持
   `SingleCombatEnv.share_observation_space` 返回契约或 `Tuple` 动作空间而探针失败，详见 `failures.md`。
5. **checkpoint 不完整**：HARL 仅保存 actor/critic（HASAC 含 target critics），不含 optimizer /
   replay buffer / alpha / RNG / 步数；GPU ValueNorm `state_dict` 为空，不能把权重当作无损续训。
