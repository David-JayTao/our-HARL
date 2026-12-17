# All-LAG Campaign Progress (2026-12-17)

> 自动监控最终快照（Updated: 2026-12-17 23:05:10 CST | STOP_TS: 2026-12-17 23:05:00 CST）；
> 以下为最终静态状态表，修正了监控运行时对旧 MAPPO、partial 状态与 HASAC 步数对齐的显示口径。
> 最终数据以 `data/training_cost_summary.csv` 与 `data/all_curves.csv` 为准。

| exp_id | algo | task | last_logged_step | target | evals | last_eval | rate_fps | wall | state |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| lag10_happo_nw_hself | happo | 2v2/NoWeapon/HierarchySelfplay | 1,500,000 | 1,500,000 | 50 | -105.981 | 141.4 | 2.948h | finished 0 |
| lag10_happo_nw_self | happo | 2v2/NoWeapon/Selfplay | 1,500,000 | 1,500,000 | 50 | 15.831 | 196.5 | 2.122h | finished 0 |
| lag10_happo_nw_vsbase | happo | 2v2/NoWeapon/vsBaseline | 1,500,000 | 1,500,000 | 50 | 30.155 | 145.0 | 2.875h | finished 0 |
| lag10_happo_sm_hself | happo | 2v2/ShootMissile/HierarchySelfplay | 1,500,000 | 1,500,000 | 50 | 1238.163 | 131.1 | 3.179h | finished 0 |
| lag10_happo_sm_hvsbase | happo | 2v2/ShootMissile/HierarchyVsBaseline | 1,500,000 | 1,500,000 | 50 | 900.817 | 132.6 | 3.143h | finished 0 |
| lag10_hasac_nw_hself | hasac | 2v2/NoWeapon/HierarchySelfplay | 610,000 | 700,000 | 5 | 31.474 | 77.6 | 2.524h | finished 0 (train 699,996 + 10K warmup) |
| lag10_hasac_nw_self | hasac | 2v2/NoWeapon/Selfplay | 610,000 | 700,000 | 5 | 8.116 | 71.0 | 2.798h | finished 0 (train 699,996 + 10K warmup) |
| lag10_hasac_nw_vsbase | hasac | 2v2/NoWeapon/vsBaseline | 1,930,000 | 2,000,000 | 16 | 30.455 | 96.6 | 5.744h | finished 0 (train 1,999,992 + 10K warmup) |
| lag10_hasac_sm_hself | hasac | 2v2/ShootMissile/HierarchySelfplay | 610,000 | 700,000 | 5 | 641.055 | 66.0 | 3.004h | finished 0 (train 699,996 + 10K warmup) |
| lag10_hasac_sm_hvsbase | hasac | 2v2/ShootMissile/HierarchyVsBaseline | 1,930,000 | 2,000,000 | 16 | 976.456 | 80.0 | 6.922h | finished 0 (train 1,999,992 + 10K warmup) |
| iclr_mappo_s1_10m_old | mappo | 2v2/NoWeapon/vsBaseline | 10,000,000 | 10,000,000 | 20 | 31.515 | — | 8.345h | completed (旧 campaign, logs in ../iclr2024_lag_fig10c/) |
| iclr_happo_s1_10m | happo | 2v2/NoWeapon/vsBaseline | 10,000,000 | 10,000,000 | 20 | 32.857 | 380.3 | 7.306h | finished 0 |
| iclr_hasac_s1_10m | hasac | 2v2/NoWeapon/vsBaseline | 5,210,000 (aligned 5,200,000) | 10,000,000 | 26 | 34.385 | 156.2 | 9.404h | partial_stopped_deadline (5.2M/10M = 52%, 23:05:14 停止) |
| iclr_hasac_s1_10m_old | hasac | 2v2/NoWeapon/vsBaseline | 4,810,000 (aligned 4,800,000) | 10,000,000 | 24 | 34.825 | 153.8 | 8.668h | partial_stopped_container_resize (48%) |

- 注：HASAC 的 target 为 train steps；`last_logged_step` 含 10K harness warmup（对齐 train step 需减 10,000）。
  官方 HASAC 700K/2M 因循环取整分别执行 699,996 / 1,999,992 train steps，全部 exit 0。
- wall 为 launch.log `start`→`end`（完整训练+评估+收尾）；HASAC 含最后评估点后继续训练到预算的时间，
  故大于 profile 到最后评估的 elapsed（如新 iclr_hasac 9.404h vs 9.249h）。

## Errors

- 所有正式 run 的 stdout 异常关键词命中数均为 0；旧 campaign MAPPO 日志见 `../iclr2024_lag_fig10c/logs/mappo/`。
- 无 OOM/NaN；成本探针失败记录见 `failures.md` 与 `data/cost_probes_results.csv`。

## Notes

- 训练于 23:05 CST 自动停止；官方 LAG 10 组全部完成 (exit 0)；ICLR HAPPO 10M 完成；
  ICLR MAPPO 旧跑 10M 完成；ICLR HASAC 于 23:05:14 停止在 5,200,000 步（partial 52%）。

## 最终归档（23:06 CST）

- 所有训练已于 23:05 自动停止；官方 LAG 10 组全部完成 (exit 0)；ICLR HAPPO 10M 完成；ICLR MAPPO 旧跑 10M 完成；ICLR HASAC 于 23:05:14 停止在 5,200,000 步（最后评估 +34.385 @ 5.2M，partial 52%）；旧 HASAC 4.8M partial 保留。
- 最终数据/图/报告见 data/、figures/、cost_report.md、final_report.md；完整结果见 data/training_cost_summary.csv（14 行，含旧 MAPPO 与旧 HASAC）。
