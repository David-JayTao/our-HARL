# Campaign Runbook — 2026-12-06

## 0. 时间锚点

| 项 | 值 |
|---|---|
| 任务开始（T0） | 2026-12-06 02:16:20 CST（UTC+8） |
| 10 小时硬截止 | 2026-12-06 12:16:20 CST |
| 用户提到的服务器 13:00 截止 | 以 12:16:20 为更早的硬截止 |
| 预留收尾 | 11:45–12:16：停止新实验、归档、图表、报告、Git |
| 停止启动新实验 | 11:30 起不再启动任何 > 30 分钟的新任务 |
| 安全中断 | 11:45 对仍在训练的实验做 checkpoint 检查；HARL 每次 eval 已保存模型 |

## 1. 实际阶段记录

| 时间 | 阶段 | 结果 |
|---|---|---|
| 02:16 | 资源与时间盘点 | 3×4090D 空闲；cgroup 48 核；47GB 工作盘；GitHub HTTPS 不稳 |
| 02:18–02:22 | 克隆 HARL、建立 our-HARL | 保留上游历史；main + repro 分支已推送？推送被 deploy key 拒绝（见 F-PUSH） |
| 02:22–02:27 | 论文与三个仓库审计 | 找到论文官方仓库 `xiaxiaoguang/LightAircraftGame`，含 10 组实验产物 |
| 02:27–02:31 | 环境克隆与 LAG 数据 | `harl` conda env；JSBSim data 33MB |
| 02:30–02:34 | HAPPO 冒烟 | RC=0；eval、checkpoint、progress 均正常 |
| 02:33–02:38 | HASAC 冒烟 | 发现小 warmup 触发 buffer IndexError；正式配置不受影响 |
| 02:35–02:42 | 吞吐基准 | HAPPO 线性扩展至 20 线程；4 泳道 aggregate 888 FPS |
| 02:42:50 | 正式 campaign 启动 | 5 泳道 × 12 worker；HAPPO 五任务 |
| 02:45–02:50 | 首轮评估 | 同步评估导致 load≈50、单次 eval 15–95 s；随后自然错开 |
| 02:48:53 | 方向 B 创新实验并行启动 | `happo_nw_vsbase_mix`，利用约 10 核余量 |
| 02:50 | 零样本对手偏移（30K 模型） | pursue -52.0019（复现训练期值）；maneuver +17.9454 |
| 02:52 | 评估口径审计 | 确认 avg 为“回合×agent”均值；自博弈表值=(红+蓝)/2；评估回合确定性重复 |
| 03:0x→06:1x | HAPPO 阶段 | 最慢 sm_hself 约 06:10 完成 1.5M |
| 05:14→08:48 | HASAC 阶段 | 每 lane 接续 700K；最后一条 sm_hself 08:48 完成 |
| 06:55–08:49 | seed2 自动接力 | lane4/0/3/2/5/1 依次启动 6 个 seed2 任务 |
| **08:48:36** | **campaign 完成** | **seed1 十组全部完成；总时长 6.10 h** |
| 08:49→11:0x | seed2 / 方向 A 消融 | 6 个 seed2 + 最后 lane 空出后启动 510K 消融 |
| 11:00–11:45 | 收尾 | 归档、图表、最终报告、Git 提交 |

## 2. 启动检查清单

1. `nvidia-smi` 无其他计算进程；`pgrep -f 'happo-lag|hasac-lag'` 为空。
2. `df -h /root/autodl-tmp` 剩余 > 20GB。
3. `conda activate harl` 下 `python -c "import harl, gym, jsbsim"` 正常。
4. 10 份配置 SHA256 与 `manifests/experiments.csv` 一致。
5. `system_monitor.py` 已运行，CSV 持续增长。
6. `launch_campaign.py` 的计划与 `configs/campaign_plan.json` 一致。
7. 启动后 10 分钟内确认：每条 lane 的 `runs/<exp_id>/results/.../progress.txt`
   出现首条评估记录（HAPPO 30K；HASAC 130K），`profile.jsonl` 有迭代记录。

## 3. 监控命令

```bash
cat experiments/2026-12-06/manifests/campaign_status.json
tail -f experiments/2026-12-06/analysis/campaign.log
tail -n 3 experiments/2026-12-06/runs/<exp_id>/stdout.log
grep ppo_iteration experiments/2026-12-06/runs/<exp_id>/profile.jsonl | tail -1
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
cat /sys/fs/cgroup/cpu.stat | grep -E 'usage_usec|nr_throttled'
```

## 4. 失败处理与回退

| 情况 | 处理 |
|---|---|
| 单实验崩溃 | 保留日志；记录 failure；从最近 checkpoint 恢复或重跑；不阻塞其他 lane |
| 调度器退出 | 直接检查 `campaign_status.json`；用 `run_one.sh` 手动补跑未完成 exp |
| CPU 严重超载 | 暂停一条 lane（TERM 该 lane 进程，保留 checkpoint），完成后重启 |
| 磁盘不足 | 清理 `runs/_bench*` 与旧 smoke；正式实验目录保留 |
| 时间不足 | 优先保证 10 组第一种子覆盖；论文节点优先于补充种子 |

## 5. 调度决策记录

| 决策 | 依据 |
|---|---|
| 5 泳道 ×12 worker，而非 3 泳道 | 实测 5 泳道单 lane 仍 210–229 FPS、聚合 1082 FPS；3 泳道会浪费 CPU |
| 首轮评估风暴后不重启 campaign | 各 lane 迭代时长/评估时长不同，评估相位会自然错开；重启损失 5+ 分钟且不保证更好 |
| 不降低 `n_eval_rollout_threads` | 评估线程数影响评估环境的集合，必须保持论文协议 |
| HASAC vsBaseline 预算 700K | 覆盖 Table 1 的 610K 节点；2M 会在 10h 窗口内挤掉其他实验 |
| 并行第 6 条创新 lane | 稳态 CPU 约 36/48 核，余量约 10 核；不挤占复现 lane 的关键路径 |
| 跑 seed2 的时机 | campaign 完成后；优先保证 seed1 十组完整 |

## 6. 已知问题

### F-PUSH：our-HARL 推送被拒

`seu_srtp_deploy` 是仅授权 SEU-SRTP 的 deploy key。`git push` 返回：

```
ERROR: Permission to David-JayTao/our-HARL.git denied to deploy key
```

本地提交完整保留；需要用户提供 our-HARL 可写的凭据（HTTPS PAT 或新的 deploy key）
后才能推送。此项不阻塞训练与本地归档。

### F-BUF：HASAC 小 warmup 的 replay buffer 越界

`OffPolicyBufferEP.sample()` 在 `cur_size < batch_size` 时索引越界。论文配置
warmup=10,000 > batch=1,000，不触发；已在冒烟测试中记录，未修改上游代码。
