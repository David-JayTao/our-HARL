# 2026-12-17 All-LAG Campaign — 失败 / 限制 / 数据质量记录

## F-UPSTREAM-1V1：upstream HARL 的 9 个 1v1 LAG 训练配置无法在 HARL LAGEnv 下运行

- **现象**：对 upstream `PKU-MARL/HARL@099d29e` 的 18 个 LAG 训练 YAML 配置 ×
  4 个 MultiDiscrete 支持算法（MAPPO/HAPPO/HAA2C/HASAC）共 72 组成本探针，
  36 组成功、36 组失败；失败的 9 个任务为：
  - `1v1/NoWeapon/Selfplay`, `1v1/NoWeapon/HierarchySelfplay`
  - `1v1/DodgeMissile/Selfplay`, `1v1/DodgeMissile/HierarchySelfplay`
  - `1v1/ShootMissile/Selfplay`, `1v1/ShootMissile/HierarchySelfplay`,
    `1v1/ShootMissile/HierarchySelfplay_nolimit`,
    `1v1/ShootMissile/HierarchyVsBaseline`, `1v1/ShootMissile/HierarchyVsBaseline_nolimit`
- **原因**（两类 upstream 兼容性限制，非本次改动引入）：
  1. 1v1 `Selfplay/HierarchySelfplay`（`use_baseline=false`，`SingleCombatTask.num_agents=2`）：
     `LAGEnv` 多智能体分支访问 `SingleCombatEnv.share_observation_space`，但 upstream
     `SingleCombatEnv` 未实现该属性（`AttributeError`）；同时其 `reset/step` 仍是单智能体
     返回契约。`lag.yaml` 官方注释只把 1v1 vsBaseline 列为 `SingleCombat` 支持任务。
  2. 1v1 `ShootMissile` 任务的动作空间是 `gym.spaces.Tuple`，而 HARL 只支持
     Box/Discrete/MultiDiscrete（官方 README 应用范围表；issue #35 作者确认不支持 Tuple），
     导致 `get_shape_from_act_space` `UnboundLocalError: act_shape`（PPO/HAA2C/MAPPO）
     或 `SoftTwinContinuousQCritic` 的 `Tuple object has no attribute nvec`（HASAC）。
- **处理**：不修改环境/算法语义去强行支持非官方任务；完整失败日志保留在服务器
  `runs_cost/<probe_id>/stdout.log`（大体积原始日志不提交 Git，逐文件记录见
  `manifests/ARCHIVE_MANIFEST.csv` 的 `probe_log` 行），错误尾行与 rc 记录在
  `data/cost_probes_results.csv`。
  **官方 `lag.yaml` 注释列出的 6 个三种场景任务选项全部测算成功**，并且成功覆盖
  9 个 upstream 任务（含 5 个官方 LAG 论文任务 + 1/heading + 3 个 1v1 vsBaseline）。
- **分类**：upstream 限制（`F-UPSTREAM-1V1`）。

## F-PREV-STOP：上一轮 ICLR campaign 在 12:48 全部进程被环境终止

- 2026-12-17 12:48 左右，1 卡→3 卡资源调整/容器重建导致旧 campaign 的训练、
  monitor、watchdog 进程全部消失：MAPPO 已完成 10M（12:24:26，安全）；
  HASAC 记录到 4.8M train steps（最后 eval 4.8M +34.825，checkpoints 至
  `step_04800000`）；HAPPO 仅记录 0.4M、无 eval、无 checkpoint。
- 旧 HASAC 未保存 optimizer/replay buffer/alpha/RNG/步数，不能无损续训；旧结果与
  日志原样保留在 `experiments/iclr2024_lag_fig10c/`（并在本 campaign 报告归档中引用）。
- 本 campaign 用新3卡/48核重跑 HAPPO 与 HASAC seed1 严格曲线；MAPPO 沿用旧 10M 完成结果。

## F-OLD-SPEED：旧 ICLR 重跑的环境与调度偏差说明

- 上一轮 HASAC 1.2M/1.4M 评估出现 −267/−383 的暂时低谷，1.6M 恢复 +32.96；
  本 campaign 新 HASAC 与旧 run 在 200K–4.8M 全部 24 个重叠 eval **逐位一致**，
  说明环境/评估口径与 seed=1 初始化可复现；该低谷为新旧 run 共有的确定性单轨迹评估下策略瞬时波动。
- 成本探针在 7 条主训练 lane 并行时利用剩余 CPU 运行（整个 campaign 最多 9 lane；资源采样见
  `data/system_monitor.csv`），其吞吐略低于完全空闲机器；报告中同时给出完整 run 的实测 wall time 与探针相对成本。
