# ICLR 2024 HASAC Figure 10(c) 复现 — LAG Cooperative Non-weapon（2 agents）

本目录是在 `our-HARL` 仓库上对 ICLR 2024 论文
*Maximum Entropy Heterogeneous-Agent Reinforcement Learning*
（arXiv:2306.10715v6）**仅 Figure 10(c)** 的独立复现实验归档。
不涉及 2025 LAG 技术报告的实验配置与结果（`experiments/2026-12-06/` 保持只读、未改动）。

- 任务：LAG Cooperative Non-weapon（2 agents，`MultipleCombat` / `2v2/NoWeapon/vsBaseline`）
- 算法：MAPPO、HAPPO、HASAC（HARL 实现）
- 预算：每个算法 10,000,000 environment steps，seed=1，共 3 个实验 / 30M env steps
- 工作分支：`repro/iclr2024-lag-fig10c-20261217`（基线 commit `ec8eb04`）
- START_TIME：2026-12-17 03:31:34 CST；硬截止 23:31:34 CST；计划停止训练 23:01:34 CST

## 目录结构

```
experiments/iclr2024_lag_fig10c/
├── README.md                    # 本文件：目录、启动/复现方式、关键结论入口
├── progress.md                  # 监控脚本自动更新的实时进度（30 s 粒度）
├── experimental_protocol.md     # 环境/算法/seed/评估/监控/数据口径协议
├── hyperparameter_audit.md      # 逐项超参数审计、来源分级(A-E)、冲突与选择、更正记录
├── hardware_benchmark.md        # 硬件、单算法与并发吞吐实测、并行方案与耗时估计
├── reproduction_results.md      # 结果表、图、真实数据分析
├── failures.md                  # 故障/修复/审计更正记录（F-GPU-MEM-BUG 等）
├── final_report.md              # 最终报告（目标、过程、完成度、结论、下一步）
├── commands.sh                  # 可复现启动/监控/停止/绘图/续训说明命令
├── configs/                     # 完整有效配置 mappo_seed1.json / happo_seed1.json / hasac_seed1.json
├── scripts/
│   ├── make_configs.py          # 生成独立 ICLR 配置
│   ├── run_train.sh             # 单算法正式训练启动封装（记录 config SHA/git SHA/命令）
│   ├── monitor_training.py      # 每 30 s 更新 progress.md、吞吐 CSV、系统监控、模型快照
│   ├── stop_training.sh         # 截止前优雅停止训练
│   ├── bench_concurrency_probe.py # 三算法并发吞吐探测（非正式数据）
│   ├── plot_results.py          # 从真实日志导出 CSV + 生成 01–08 图（≥300 DPI）
│   └── make_archive_manifest.py # 生成 artifacts/ARCHIVE_MANIFEST.csv
├── logs/
│   ├── mappo/ happo/ hasac/     # 各自 stdout.log、launch.log、profile.jsonl、exit_code 及 HARL run 目录
│   └── system_monitor.csv, throughput_<algo>.csv 等
├── checkpoints/{mappo,happo,hasac}/step_<step>/  # 每个 eval 点的 models 快照（含 latest.txt）
├── data/{mappo,happo,hasac}_seed1.csv, summary.csv
├── figures/                     # 01–08 复现图（PNG/PDF, 300 DPI）
├── reference/                   # 论文 PDF、抽取文本、Figure 10 图片
└── artifacts/ARCHIVE_MANIFEST.csv
```

## 快速结果入口

- 实时进度：`progress.md`
- 超参数与来源/冲突：`hyperparameter_audit.md`
- 吞吐与并行方案：`hardware_benchmark.md`
- 复现结果与图：`reproduction_results.md`、`figures/`
- 问题与修复：`failures.md`
- 最终总结与剩余时间：`final_report.md`

## 数据与绘图口径

- 所有曲线来自真实 `progress.txt` 评估记录与 `profile.jsonl` wall-clock；不插值、
  不填充未完成区间、不从论文图片猜测原始数据；曲线止于实际最后训练/评估步。
- 颜色：MAPPO 绿 `#2ca02c`，HAPPO 蓝 `#1f77b4`，HASAC 紫 `#9467bd`；x 轴为
  Environment Steps (M)（训练 env steps，HASAC 已减去 10K warmup 以统一口径）。
- 平滑：Gaussian kernel，sigma = 500,000 env steps，在每个观测 eval 点加权平均，
  不重采样/不外推；raw 与 smoothed 分开保存（`03_*` raw、`04_*` smoothed）。
- 单 seed（seed=1）；不绘制跨 seed 方差阴影（论文阴影为 ≥4 seeds）。

## 一次完整复现流程

```bash
cd /root/autodl-tmp/our-HARL
source /root/miniconda3/etc/profile.d/conda.sh && conda activate harl
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 0) 生成独立配置（不触碰历史实验）
python experiments/iclr2024_lag_fig10c/scripts/make_configs.py

# 1) 正式训练（并行方案见 hardware_benchmark.md；commands.sh 提供可复制命令）
bash experiments/iclr2024_lag_fig10c/scripts/run_train.sh mappo
bash experiments/iclr2024_lag_fig10c/scripts/run_train.sh happo
bash experiments/iclr2024_lag_fig10c/scripts/run_train.sh hasac

# 2) 监控（另开进程/tmux/setsid）
python experiments/iclr2024_lag_fig10c/scripts/monitor_training.py

# 3) 停止（截止前 30 分钟）与数据/绘图/归档
bash experiments/iclr2024_lag_fig10c/scripts/stop_training.sh
python experiments/iclr2024_lag_fig10c/scripts/plot_results.py
python experiments/iclr2024_lag_fig10c/scripts/make_archive_manifest.py
```

## 关键已知限制 / 代码差异

1. `harl/models/base/act.py` 的 MultiDiscrete 熵广播 bug（上游 HARL 同样存在）：
   最小修复已提交，`entropy_coef=0` 下与修复前 1-iteration 参数 bitwise identical
   （证明见 `failures.md` F-GPU-MEM-BUG）。HASAC 不经过该分支。
2. `LAGEnv.seed()` 为空实现；2v2 环境 reset 固定、baseline 确定性，seed=1 控制
   Python/NumPy/PyTorch RNG；见 `failures.md` F-LAG-SEED。
3. HASAC 超参数依据论文各域表与官方 tuned_configs 取
   `use_huber_loss=False, use_valuenorm=False`；LAG Table 18 未列这两项，
   冲突与更正见 `hyperparameter_audit.md` §2.5、`failures.md` F-AUDIT-TABLE4。
4. HARL checkpoint 仅含 actor/critic 权重（且 GPU 下 ValueNorm state_dict 为空），
   不含 optimizer / replay buffer / alpha 对象 / RNG / 步数，无法无损续训；
   每个 eval 点快照保存在 `checkpoints/<algo>/step_*/`，不提交进 Git。
5. 单 seed 仅作趋势性初步证据，不宣称统计显著。
