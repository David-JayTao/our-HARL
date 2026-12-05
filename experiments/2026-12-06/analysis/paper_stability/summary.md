# 论文 HAPPO 训练稳定性（从作者 TensorBoard 提取）

这些是论文官方仓库的日志，不是本项目的训练结果。

| slug | value_loss_mean | value_loss_std | value_loss_max | value_loss_spike_ratio | critic_grad_norm_mean | critic_grad_norm_max | critic_grad_spike_ratio | eval_min | eval_max | eval_largest_drop |
|---|---|---|---|---|---|---|---|---|---|---|
| nw_hself | 0.01 | 0.0192 | 0.279 | 49.9 | 0.302 | 1.82 | 7.67 | -161 | 32.3 | -102 |
| nw_self | 0.00631 | 0.0157 | 0.152 | 21.1 | 0.166 | 2.15 | 9.22 | -99.3 | 10.6 | -81.5 |
| nw_vsbase | 0.0749 | 0.228 | 1.48 | 109 | 0.807 | 7.85 | 19.7 | -228 | -52.1 | -121 |
| sm_hself | 0.0393 | 0.102 | 0.735 | 52.4 | 0.506 | 4.48 | 7.06 | -15.3 | 1.5e+03 | -803 |
| sm_hvsbase | 0.0131 | 0.0296 | 0.254 | 59.7 | 0.302 | 2.52 | 5.88 | -27.7 | 1.26e+03 | -705 |
