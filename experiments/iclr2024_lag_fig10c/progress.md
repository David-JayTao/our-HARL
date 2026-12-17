# ICLR 2024 HASAC Figure 10(c) 复现进度

> **归档状态（2026-12-17 23:05 CST）**：本目录第一阶段 campaign 于 12:48 因容器热扩容
> （1 GPU/16 核 → 3 GPU/48 核）中止。最终汇总见
> [`../2026-12-17_lag_all/final_report.md`](../2026-12-17_lag_all/final_report.md)；
> 后续 HAPPO 10M 完成、HASAC 5.2M partial 见新 campaign。

- 任务开始START_TIME：2026-12-17 03:31:34 CST（UTC+8）
- 硬截止：2026-12-17 23:31:34 CST（START + 20h）
- 计划停止训练：2026-12-17 23:01:34 CST（提前 30 分钟）
- 工作分支：`repro/iclr2024-lag-fig10c-20261217`（基于 `ec8eb04`）
- 目标：LAG Cooperative Non-weapon（2 agents，`2v2/NoWeapon/vsBaseline`），
  MAPPO/HAPPO/HASAC 各 10,000,000 env steps，seed=1。

## 当前状态

- [x] 环境检查：1×RTX 4090D（24GB），cgroup CPU 16 核，RAM ~1TB，工作盘 46GB 可用。
- [x] 论文/官方仓库/issue #26 超参数核对（详见 `hyperparameter_audit.md`）。
- [x] 独立配置生成：`configs/{mappo,happo,hasac}_seed1.json`。
- [x] 环境 smoke test：2 agents，obs 27，share 108，action MultiDiscrete([3,5,3])；
      与上游 HARL main 逐步 reward 一致。
- [x] 吞吐量基准（旧环境 1 卡/16 核，详见 `hardware_benchmark.md`）。
- [x] MAPPO 10M 完成（12:24，final +31.515）。
- [x] HAPPO 10M：旧 campaign 0.4M 时被中止；新 campaign 重跑完成（final +32.857）。
- [x] HASAC 10M：旧 campaign 4.8M 被中止；新 campaign 跑到 5.2M partial（final +34.385@5.2M），未达 10M（严格复现仍为 partial）。
- [x] 结果图与最终报告：在 `../2026-12-17_lag_all/` 统一归档。

## 日志

（旧 campaign 训练日志保存在本目录 `logs/`，大体积文件不提交 Git；后续记录不再写入本文件。）
