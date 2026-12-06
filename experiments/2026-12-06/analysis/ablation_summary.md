# Direction-A 510K ablations (NoWeapon Selfplay, HAPPO, seed1)

| arm | intervention | reached step | final eval | last-40% eval std | last-40% max drop | critic grad p95 | critic grad spike |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline_seed1 | 无干预（论文配置，seed1） | 510000 | 5.16 | 26.74 | -46.91 | 0.534 | 7.8 |
| a2_critic_epoch3 | critic_epoch 5→3 | 510000 | -15.67 | 34.10 | -42.36 | 0.644 | 9.5 |
| a3_no_valuenorm | 关闭 ValueNorm | 510000 | 7.53 | 4.47 | -2.76 | 16.824 | 2.0 |
| a3_huber_delta1 | Huber delta 10→1 | 360000 | 3.51 | 5.84 | -7.71 | 0.554 | 7.6 |
