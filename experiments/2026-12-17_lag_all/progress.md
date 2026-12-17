# All-LAG Campaign Progress (2026-12-17)

- Updated: 2026-12-17 23:05:10 CST | STOP_TS: 2026-12-17 23:05:00 CST
| exp_id | algo | task | steps | target | evals | last_eval | rate_fps | elapsed | state |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| lag10_happo_nw_hself | happo | 2v2/NoWeapon/HierarchySelfplay | 1,500,000 | 1,500,000 | 50 | -105.981 | 141.4 | 2.95h | finished 0 |
| lag10_happo_nw_self | happo | 2v2/NoWeapon/Selfplay | 1,500,000 | 1,500,000 | 50 | 15.831 | 196.5 | 2.12h | finished 0 |
| lag10_happo_nw_vsbase | happo | 2v2/NoWeapon/vsBaseline | 1,500,000 | 1,500,000 | 50 | 30.155 | 145.0 | 2.87h | finished 0 |
| lag10_happo_sm_hself | happo | 2v2/ShootMissile/HierarchySelfplay | 1,500,000 | 1,500,000 | 50 | 1238.163 | 131.1 | 3.18h | finished 0 |
| lag10_happo_sm_hvsbase | happo | 2v2/ShootMissile/HierarchyVsBaseline | 1,500,000 | 1,500,000 | 50 | 900.817 | 132.6 | 3.14h | finished 0 |
| lag10_hasac_nw_hself | hasac | 2v2/NoWeapon/HierarchySelfplay | 600,000 | 700,000 | 5 | 31.474 | 77.6 | 2.15h | finished 0 |
| lag10_hasac_nw_self | hasac | 2v2/NoWeapon/Selfplay | 600,000 | 700,000 | 5 | 8.116 | 71.0 | 2.35h | finished 0 |
| lag10_hasac_nw_vsbase | hasac | 2v2/NoWeapon/vsBaseline | 1,920,000 | 2,000,000 | 16 | 30.455 | 96.6 | 5.52h | finished 0 |
| lag10_hasac_sm_hself | hasac | 2v2/ShootMissile/HierarchySelfplay | 600,000 | 700,000 | 5 | 641.055 | 66.0 | 2.52h | finished 0 |
| lag10_hasac_sm_hvsbase | hasac | 2v2/ShootMissile/HierarchyVsBaseline | 1,920,000 | 2,000,000 | 16 | 976.456 | 80.0 | 6.67h | finished 0 |
| iclr_mappo_s1_10m | mappo | 2v2/NoWeapon/vsBaseline | 0 | 10,000,000 | 0 | — | — | — | not running |
| iclr_happo_s1_10m | happo | 2v2/NoWeapon/vsBaseline | 10,000,000 | 10,000,000 | 20 | 32.857 | 380.3 | 7.30h | finished 0 |
| iclr_hasac_s1_10m | hasac | 2v2/NoWeapon/vsBaseline | 5,200,000 | 10,000,000 | 26 | 34.385 | 156.2 | 9.25h | not running |

- System: GPUs util/mem=0/1;0/1;0/1; cgroup cores=4.14/48; mem=2.63 GiB

## Errors
- lag10_happo_nw_hself: hits=0
- lag10_happo_nw_self: hits=0
- lag10_happo_nw_vsbase: hits=0
- lag10_happo_sm_hself: hits=0
- lag10_happo_sm_hvsbase: hits=0
- lag10_hasac_nw_hself: hits=0
- lag10_hasac_nw_self: hits=0
- lag10_hasac_nw_vsbase: hits=0
- lag10_hasac_sm_hself: hits=0
- lag10_hasac_sm_hvsbase: hits=0
- iclr_mappo_s1_10m: no stdout yet
- iclr_happo_s1_10m: hits=0
- iclr_hasac_s1_10m: hits=0

## Notes
- Training auto-stops at 23:05; each run exits at its official num_env_steps.

## 最终归档（23:06 CST）
- 所有训练已于 23:05 自动停止；官方 LAG 10 组全部完成 (exit 0)；ICLR HAPPO 10M 完成；ICLR MAPPO 旧跑 10M 完成；ICLR HASAC 于 23:05 停止在 5,200,000 步（最后评估 +34.385 @ 5.2M，partial 52%）。
- 最终数据/图/报告见 data/、figures/、cost_report.md、final_report.md；完整结果见 data/training_cost_summary.csv。
