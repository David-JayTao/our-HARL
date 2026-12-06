# 最终 13 问的自动数据底稿

由 `final_answers.py` 从 manifest、cost_summary、results_summary 生成；解释性结论见 `docs/reproduction_results.md` 与最终报告。

## Q1 完成度（seed1 十组 + seed2 六个任务 + 方向 A 消融）

| exp_id | 状态 | 实际/计划步数 | 最终奖励 | wall(h) |
|---|---|---:|---:|---:|
| happo_nw_hself | completed | 1500000/1500000 | -16.242948894886077 | 3.281388888888889 |
| happo_nw_self | completed | 1500000/1500000 | -28.10647740083524 | 2.506388888888889 |
| happo_nw_vsbase | completed | 1500000/1500000 | 32.548245084502696 | 2.6013888888888888 |
| happo_sm_hself | completed | 1500000/1500000 | 418.6534916761895 | 3.4830555555555556 |
| happo_sm_hvsbase | completed | 1500000/1500000 | 1540.3500951796625 | 2.8644444444444446 |
| hasac_nw_hself | completed_no_final_eval | 610000/700000 | 31.473590961175535 | 2.1838888888888888 |
| hasac_nw_self | completed_no_final_eval | 610000/700000 | 8.116227839036254 | 2.4741666666666666 |
| hasac_nw_vsbase | completed_no_final_eval | 610000/700000 | 31.111046520276027 | 1.6 |
| hasac_sm_hself | completed_no_final_eval | 610000/700000 | 641.0545277611691 | 2.6125 |
| hasac_sm_hvsbase | completed_no_final_eval | 610000/700000 | 396.4689649930592 | 1.8647222222222222 |
| happo_nw_hself_s2 | completed | 1500000/1500000 | -89.67320987603271 | 3.483888888888889 |
| happo_nw_self_s2 | completed | 1500000/1500000 | 9.260527270699908 | 2.567222222222222 |
| happo_nw_vsbase_s2 | completed | 1500000/1500000 | 30.6786053121286 | 2.671666666666667 |
| happo_sm_hself_s2 | missing | 0/1500000 | — | — |
| happo_sm_hvsbase_s2 | missing | 0/1500000 | — | — |
| hasac_nw_hself_s2 | missing | 0/700000 | — | — |
| hasac_nw_self_s2 | completed_no_final_eval | 610000/700000 | 0.19966109626768969 | 2.6058333333333334 |
| hasac_nw_vsbase_s2 | missing | 0/700000 | — | — |
| hasac_sm_hself_s2 | completed_no_final_eval | 610000/700000 | 851.334026428826 | 2.5855555555555556 |
| hasac_sm_hvsbase_s2 | completed_no_final_eval | 610000/700000 | 606.6316905740761 | 1.9088888888888889 |
| a2_critic_epoch3 | completed | 510000/510000 | -15.671023727474402 | 0.935 |
| a2_critic_epoch8 | missing | 0/510000 | — | — |
| a3_no_valuenorm | completed | 510000/510000 | 7.527264716327862 | 0.8480555555555556 |
| a3_huber_delta1 | completed | 510000/510000 | -5.622552615430656 | 0.8913888888888889 |
| a4_critic_lr2.5e-4 | completed | 510000/510000 | 10.347670995701316 | 0.8077777777777778 |
| a3_no_valuenorm_s2 | completed | 510000/510000 | -10.322035745332514 | 0.8636111111111111 |

- 完成计划预算（末次评估到达计划步数）：['happo_nw_hself', 'happo_nw_self', 'happo_nw_vsbase', 'happo_sm_hself', 'happo_sm_hvsbase', 'happo_nw_hself_s2', 'happo_nw_self_s2', 'happo_nw_vsbase_s2', 'a2_critic_epoch3', 'a3_no_valuenorm', 'a3_huber_delta1', 'a4_critic_lr2.5e-4', 'a3_no_valuenorm_s2']
- 训练完成但末次评估低于计划步数（HASAC 每 120K 才评估）：['hasac_nw_hself', 'hasac_nw_self', 'hasac_nw_vsbase', 'hasac_sm_hself', 'hasac_sm_hvsbase', 'hasac_nw_self_s2', 'hasac_sm_hself_s2', 'hasac_sm_hvsbase_s2']
- 部分完成（仍在运行或已停止）：无
- 未启动：['happo_sm_hself_s2', 'happo_sm_hvsbase_s2', 'hasac_nw_hself_s2', 'hasac_nw_vsbase_s2', 'a2_critic_epoch8']

## Q4 与论文节点的对照

见 `analysis/paper_comparison.md`（逐节点 ours/paper/delta）。

## Q5–Q7 每轮与单实验耗时

| exp_id | rollout_s/iter | train_s/iter | eval 均值(s) | train_s/call | env FPS | wall(h) |
|---|---:|---:|---:|---:|---:|---:|
| happo_nw_hself | 5.849 | 0.309 | 80.009 | — | — | 3.281388888888889 |
| happo_nw_self | 5.974 | 0.357 | 19.872 | — | — | 2.506388888888889 |
| happo_nw_vsbase | 4.423 | 0.169 | 70.212 | — | — | 2.6013888888888888 |
| happo_sm_hself | 7.517 | 0.353 | 51.639 | — | — | 3.4830555555555556 |
| happo_sm_hvsbase | 5.744 | 0.192 | 55.390 | — | — | 2.8644444444444446 |
| hasac_nw_hself | — | — | 107.216 | 0.068 | 319.160 | 2.1838888888888888 |
| hasac_nw_self | — | — | 19.331 | 0.092 | 352.961 | 2.4741666666666666 |
| hasac_nw_vsbase | — | — | 86.647 | 0.045 | 350.964 | 1.6 |
| hasac_sm_hself | — | — | 78.555 | 0.082 | 254.414 | 2.6125 |
| hasac_sm_hvsbase | — | — | 84.911 | 0.052 | 291.196 | 1.8647222222222222 |

## Q8 全量耗时

- 已完成/已运行实验的 wall-clock 总和：45.6 lane-hours；
- 5 泳道并行时的 campaign 实际跨度见 `campaign_status.json` 的起止时间；
- 单 lane 理论总和 = Σ(HAPPO 1.5M + HASAC 700K) ≈ 21 h（见 hardware_benchmark.md）。

## Q9 三卡并行收益

- 单 lane HAPPO 12 线程：225 FPS；
- 4 泳道聚合：888.5 FPS（3.95×）；5 泳道聚合：1082.0 FPS（4.81×）；
- 单 lane 吞吐不因 4/5 泳道下降（216–229 FPS），收益来自同时运行多个独立实验。

## Q10 瓶颈

- campaign 窗口均值：GPU0/1/2 = 20.3/18.5/14.9% 利用率；
- 训练进程 CPU 合计 3186%（约 32 核），load1 45.7，内存 41.6 GB；
- HAPPO：CPU 侧 JSBSim + 主进程串行数据搬运是瓶颈；
- HASAC：每步约 1 次梯度更新，5 泳道下 actor 单次更新约 65–80 ms，GPU/主进程是瓶颈。

## Q11 一次创新训练的成本

- HAPPO 1.5M：约 2.4–3.6 h（依任务与评估长度）；510K：约 0.9–1.3 h；
- HASAC 700K：约 1.7–2.0 h；250K：约 0.7–0.9 h；
- 5 组消融 × 510K 并行：约 1.0–1.5 h（含评估竞争）。

## Q12 已获初步支持的创新方向

- B1（混合 baseline）未被证实：固定 pursue 模型 seed1/seed2 对训练对手 +32.55/+30.68，但 held-out straight 为 -124.87/-3.57，种子方差 120 分；混合模型 worst-case -65.05 落在该区间内，不能归因于 B1。Shoot 上混合模型三对手全部变差（137.66 -> 21.64），当前配方不建议继续。
- A（critic 稳定性）：论文自身日志的 critic 相关性弱（有符号跌幅 vs value-loss std：-0.089~+0.138；critic grad max 最大 |ρ|=0.275）。本项目 510K 消融：critic_epoch=3 失败（-15.67）；Huber δ=1 失败（-5.62）；关闭 ValueNorm 的稳定性效应两 seed 复现（Δeval std 4.47/9.29 vs 基线 26.7/18.9），但最终回报seed1 +7.53、seed2 -10.32，回报效应不可复现。**critic lr=2.5e-4 是唯一候选：+10.35（基线 +5.16/+6.95），末段 Δeval std 2.77、最大跌幅 -4.44，单 seed 待复现。**
- C（credit assignment）：队伍拆分显示严重红蓝不对称（论文 Shoot 1.02M 910.50 = (1852.17 + -31.17)/2；本次 nw_self 1.5M 为 -7.78 / -48.43，sm_hself 为 +463.09 / +374.22），支持“平均值掩盖弱队”的问题定义。动作层诊断（每设置一回合）显示三个设置（NoWeapon seed1/seed2、Shoot seed1）的弱队同队动作 TV 都低于强队（0.412<0.799；0.462<0.807；0.425<0.563）。但论文 NoWeapon 均衡模型两队均约 0.49、论文 Shoot 模型反而是强队更同质（0.370<0.568），说明该模式不能外推，因果方向未定。

## Q13 继续/放弃

- 继续：B 的问题定义，但 B1 必须先补混合模型 seed2/seed3 与配对设计；Shoot 当前混合配方放弃；C 的离线分析与奖励分解小实验；
- 继续（需复现）：A4（critic lr=2.5e-4）需补 seed2/1.5M/第二任务；- 放弃：A 的 critic_epoch=3、Huber δ=1、ValueNorm 回报效应；A3NV 只保留“降低评估波动”的机制性观察；暂缓：A1 代码级裁剪；
- 放弃/降低优先级：D2/D3（连续高层动作、联合训练低层）在 10h 窗口内不可验证。

