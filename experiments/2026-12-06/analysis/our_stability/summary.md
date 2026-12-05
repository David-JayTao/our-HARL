# 本项目 HAPPO 运行稳定性（进行中）

| exp_id | value_loss_mean | value_loss_std | value_loss_max | value_loss_spike_ratio | critic_grad_norm_mean | critic_grad_norm_max | critic_grad_spike_ratio | entropy_within_team0_std | entropy_within_team1_std | eval_n | eval_min | eval_max | eval_largest_drop | corr_drop_vl_std | corr_drop_critic_grad_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| happo_nw_hself | 0.0158 | 0.0473 | 0.362 | 80.5 | 0.315 | 3.31 | 17.8 | 0.346 | 0.43 | 50 | -187 | 31.3 | -97.1 | 0.14 | 0.0782 |
| happo_nw_self | 0.00603 | 0.0137 | 0.138 | 18.8 | 0.16 | 1.93 | 9.65 | 0.248 | 0.23 | 50 | -122 | 12.3 | -46.9 | 0.0336 | -0.0452 |
| happo_nw_vsbase | 0.0123 | 0.0338 | 0.335 | 74.5 | 0.279 | 1.94 | 9.04 | None | None | 50 | -91.8 | 33.5 | -71.9 | -0.0894 | -0.0674 |
| happo_sm_hself | 0.0395 | 0.111 | 0.792 | 69.6 | 0.473 | 3.48 | 6.14 | 0.234 | 0.286 | 50 | -52.4 | 1.42e+03 | -978 | -0.106 | -0.275 |
| happo_sm_hvsbase | 0.0247 | 0.0427 | 0.42 | 14.7 | 0.481 | 3.68 | 5.34 | None | None | 50 | -52.8 | 1.75e+03 | -973 | 0.0231 | -0.0708 |
