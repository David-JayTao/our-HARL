# ICLR 2024 HASAC Figure 10(c) 复现进度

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
- [ ] 吞吐量基准（进行中）
- [ ] 正式训练 MAPPO / HAPPO / HASAC 各 10M
- [ ] 结果图表与报告

## 日志

（训练启动后每 30 分钟更新）
