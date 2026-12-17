# 复现结果（ICLR 2024 Figure 10(c)：LAG Cooperative Non-weapon，2 agents）

> 状态：**已归档（部分完成）**。旧 campaign 于 2026-12-17 12:48 CST 被容器热扩容中止；
> 后续重跑见 [`../2026-12-17_lag_all/final_report.md`](../2026-12-17_lag_all/final_report.md)。
> 所有数字来自真实 `progress.txt` 与 `profile.jsonl`，不插值、不伪造。

## 1. 数据来源与口径

- 每个算法 seed=1 的 10M env steps 目标；日志见 `logs/<algo>/`，新 campaign 日志见
  `../2026-12-17_lag_all/runs/iclr_{happo,hasac}_s1_10m/`。
- 评估回报来自 `progress.txt`；耗时来自 `profile.jsonl`（wall-clock）。
- x 轴为训练环境步数（M steps）：MAPPO/HAPPO 直接为 progress step；HASAC 原日志 step 含
  10,000 warmup 步，对齐训练步 = `harness_step - 10000`，最终 10M 对齐目标对应实际 env 交互 10.01M。
- 单 seed=1，不绘制跨 seed 方差阴影；论文 Figure 10(c) 阴影来自 ≥4 seeds。
- 平滑与绘图：新 campaign 使用真实 eval 点（`all_curves.csv`），无重采样/外推；图见
  `../2026-12-17_lag_all/figures/iclr_fig10c_reproduction.{png,pdf}`。

## 2. 完成度与最终结果表

| 算法 | 目标步数 | 实际步数（最终记录） | seed | 最终回报 | wall time | 状态 | 来源 |
|---|---:|---:|---:|---:|---:|---|---|
| MAPPO | 10,000,000 | 10,000,000 | 1 | **+31.515** | 8.345 h | completed (exit 0) | 本目录旧 campaign，checkpoint `checkpoints/mappo/step_10000000` |
| HAPPO | 10,000,000 | 400,000（旧）；10,000,000（新） | 1 | 旧无 eval；新 **+32.857** | 旧 0.36 h；新 7.306 h | 旧 partial；新 completed (exit 0) | 新 `../2026-12-17_lag_all/runs/iclr_happo_s1_10m/checkpoints/step_10000000` |
| HASAC | 10,000,000 | 4,800,000（旧）；5,200,000（新） | 1 | 旧 **+34.825@4.8M**；新 **+34.385@5.2M** | 旧 8.67 h（profile 至 4.8M）；新 9.40 h（至 23:05:14 停止；profile 至 5.2M 9.249 h） | **partial**（新旧均未到 10M） | 旧 `checkpoints/hasac/step_04800000`；新 `../2026-12-17_lag_all/runs/iclr_hasac_s1_10m/checkpoints/step_05200000` |

## 3. 结果指标与观察（FACT / LIMITATION）

- **FACT**：MAPPO 完整 10M，final +31.515；2M 后稳定在 +28.5~+33.4（旧 campaign 数据）。
- **FACT**：HAPPO 新 campaign 完整 10M，final +32.857；2M 后仍有大幅波动（−159.6@2M 等）。
- **FACT**：HASAC 新 run 与旧 run 在 200K–4.8M 全部 24 个重叠评估点逐位一致（含 +29.121@200K、
  +30.627@400K、−68.263@600K、−267.33@1.2M、−382.77@1.4M，1.6M 均恢复 +32.96）；新 run 到
  5.2M 最后评估 +34.385；该低谷为确定性单轨迹评估波动，不是 NaN。
- **LIMITATION**：HASAC 未完成 10M，严格意义上 Figure 10(c) 复现未完成；单 seed=1 不能给出跨 seed
  方差或统计显著性；`entropy_coef=0` 下 `act.py` 熵修复不影响 MAPPO/HAPPO ICLR 数值，
  但官方 LAG HAPPO `entropy_coef=0.01` 轨迹与论文/历史不同（见新 campaign 报告 §5）。

## 4. 图表与归档清单

本目录 `figures/` 与 `data/` 为空（旧 campaign 在绘图前被中止）；最终图与 CSV 均在新 campaign：

- `../2026-12-17_lag_all/figures/iclr_fig10c_reproduction.{png,pdf}`（MAPPO 完整 + HAPPO 完整 + HASAC partial）
- `../2026-12-17_lag_all/figures/iclr_old_hasac_partial.{png,pdf}`（旧 HASAC 4.8M partial）
- `../2026-12-17_lag_all/data/all_curves.csv`（新 campaign 全部真实评估点 + 旧 MAPPO 10M +
  旧 HASAC 4.8M partial，exp_id 分别为 `iclr_mappo_s1_10m_old` / `iclr_hasac_s1_10m_old`）
- 旧 campaign 原始日志/checkpoint/论文 reference 保存在服务器本目录 `logs/`、`checkpoints/`、`reference/`，
  体积大不提交 Git；文件清单与 SHA256 见 `../2026-12-17_lag_all/manifests/ARCHIVE_MANIFEST.csv`。
