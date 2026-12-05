# 最终 13 问的自动数据底稿

由 `final_answers.py` 从 manifest、cost_summary、results_summary 生成；解释性结论见 `docs/reproduction_results.md` 与最终报告。

## Q1 十组实验完成度

| exp_id | 状态 | 实际/计划步数 | 最终奖励 | wall(h) |
|---|---|---:|---:|---:|
| happo_nw_hself | partial | 60000/1500000 | -2.953439723246107 | — |
| happo_nw_self | partial | 90000/1500000 | -6.116933321563151 | — |
| happo_nw_vsbase | partial | 90000/1500000 | -88.01311582445064 | — |
| happo_sm_hself | partial | 60000/1500000 | 114.7528483821364 | — |
| happo_sm_hvsbase | partial | 60000/1500000 | 215.49972110755965 | — |
| hasac_nw_hself | missing | 0/700000 | — | — |
| hasac_nw_self | missing | 0/700000 | — | — |
| hasac_nw_vsbase | missing | 0/700000 | — | — |
| hasac_sm_hself | missing | 0/700000 | — | — |
| hasac_sm_hvsbase | missing | 0/700000 | — | — |

- 完成计划预算：（见上表）
- 未完成：['happo_nw_hself', 'happo_nw_self', 'happo_nw_vsbase', 'happo_sm_hself', 'happo_sm_hvsbase', 'hasac_nw_hself', 'hasac_nw_self', 'hasac_nw_vsbase', 'hasac_sm_hself', 'hasac_sm_hvsbase']

## Q4 与论文节点的对照

见 `analysis/paper_comparison.md`（逐节点 ours/paper/delta）。

## Q5–Q7 每轮与单实验耗时

| exp_id | rollout_s/iter | train_s/iter | eval 均值(s) | train_s/call | env FPS | wall(h) |
|---|---:|---:|---:|---:|---:|---:|
| happo_nw_hself | 5.804 | 0.308 | 80.308 | — | — | — |
| happo_nw_self | 5.978 | 0.358 | 19.982 | — | — | — |
| happo_nw_vsbase | 4.435 | 0.169 | 70.393 | — | — | — |
| happo_sm_hself | 7.662 | 0.354 | 59.347 | — | — | — |
| happo_sm_hvsbase | 5.828 | 0.194 | 34.013 | — | — | — |

## Q8 全量耗时

- 已完成/已运行实验的 wall-clock 总和：0.0 lane-hours；
- 5 泳道并行时的 campaign 实际跨度见 `campaign_status.json` 的起止时间；
- 单 lane 理论总和 = Σ(HAPPO 1.5M + HASAC 700K) ≈ 21 h（见 hardware_benchmark.md）。

## Q9 三卡并行收益

- 单 lane HAPPO 12 线程：225 FPS；
- 4 泳道聚合：888.5 FPS（3.95×）；5 泳道聚合：1082.0 FPS（4.81×）；
- 单 lane 吞吐不因 4/5 泳道下降（216–229 FPS），收益来自同时运行多个独立实验。

## Q10 瓶颈

- campaign 窗口均值：GPU0/1/2 = 13.3/11.4/10.6% 利用率；
- 训练进程 CPU 合计 3856%（约 39 核），load1 52.5，内存 40.5 GB；
- HAPPO：CPU 侧 JSBSim + 主进程串行数据搬运是瓶颈；
- HASAC：每步 1 次梯度更新，更新开销（actor 约 43ms/次）主导，GPU/主进程是瓶颈。

## Q11 一次创新训练的成本

- HAPPO 1.5M：约 2.4–3.6 h（依任务与评估长度）；510K：约 0.9–1.3 h；
- HASAC 700K：约 1.7–2.0 h；250K：约 0.7–0.9 h；
- 5 组消融 × 510K 并行：约 1.0–1.5 h（含评估竞争）。

## Q12 已获初步支持的创新方向

- B1（混合 baseline）：30K 零样本显示未见对手 maneuver 反而更好（+17.95 vs 训练对手 -52.00）；最终模型 2×2 评估完成后更新。
- A（critic 稳定性）：论文自身日志的相关性弱（−0.58~+0.38）；本项目消融包已就绪但尚未运行。
- C（credit assignment）：队伍拆分显示严重红蓝不对称（如 nw_self 90K：+16.6 / −28.8），支持“平均值掩盖弱队”的问题定义。

## Q13 继续/放弃

- 继续：B1（等最终模型证据）、C 的离线分析与奖励分解小实验；
- 暂缓：A1 代码级 critic 裁剪（先做配置级消融）；
- 放弃/降低优先级：D2/D3（连续高层动作、联合训练低层）在 10h 窗口内不可验证。

