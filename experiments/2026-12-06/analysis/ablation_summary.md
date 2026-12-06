# Direction-A 510K ablations (NoWeapon Selfplay, HAPPO, seed1)

| arm | intervention | reached step | final eval | last-40% eval std | last-40% max drop | critic grad p95 | critic grad spike |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline_seed1 | 无干预（论文配置，seed1） | 510000 | 5.16 | 26.74 | -46.91 | 0.534 | 7.8 |
| baseline_seed2 | 无干预（论文配置，seed2） | 510000 | 6.95 | 18.85 | -23.75 | 0.555 | 4.0 |
| a2_critic_epoch3 | critic_epoch 5→3 | 510000 | -15.67 | 34.10 | -42.36 | 0.644 | 9.5 |
| a3_no_valuenorm | 关闭 ValueNorm | 510000 | 7.53 | 4.47 | -2.76 | 16.824 | 2.0 |
| a3_no_valuenorm_s2 | 关闭 ValueNorm（seed2 复现） | 510000 | -10.32 | 9.29 | -13.03 | 17.298 | 1.6 |
| a3_huber_delta1 | Huber delta 10→1 | 510000 | -5.62 | 6.73 | -7.80 | 0.488 | 8.4 |
| a4_critic_lr2.5e-4 | critic_lr 5e-4→2.5e-4 | 510000 | 10.35 | 2.77 | -4.44 | 0.687 | 5.4 |
