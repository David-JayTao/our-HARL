# 失败与修复记录（2026-12-06 campaign）

格式：Failure ID / 实验 / 现象 / 原因 / 修复 / 验证 / 分类。

---

## F-PUSH — our-HARL 推送被 GitHub 拒绝

- **现象**：`git push origin main` 返回
  `ERROR: Permission to David-JayTao/our-HARL.git denied to deploy key`。
- **原因**：`/root/.ssh/seu_srtp_deploy` 是仅授权 SEU-SRTP 仓库的 deploy key，
  没有 our-HARL 的写权限。
- **修复**：无法在会话内修复（需要用户提供 our-HARL 可写的 PAT 或新的
  deploy key / SSH key）。所有工作在本地完整提交，未 force push。
- **验证**：`git log` 完整；`git status` 干净（除运行产物）。
- **分类**：权限/环境。

## F-EVAL-1 — 首次 HASAC checkpoint 评估缺少 prep_rollout

- **实验**：`eval_paper_hasac_nw_hself` 的第一次尝试
  （失败目录：`.../seed-00001-2026-12-06-02-45-12/`，progress 为空）。
- **现象**：构造 OffPolicyHARunner 后调用 `runner.prep_rollout()` 抛
  `AttributeError: 'OffPolicyHARunner' object has no attribute 'prep_rollout'`。
- **原因**：`prep_rollout` 只存在于 on-policy runner；off-policy actor
  通过 `turn_on_grad/turn_off_grad` 管理，评估前不需要调用。
- **修复**：`eval_paper_checkpoint.py` 中把 `runner.prep_rollout()` 移入
  `algo == "happo"` 分支；HASAC 直接 `runner.eval(step)`。
- **验证**：成功复算 30.1965154985616，与论文 610K 值一致。
  （失败的目录仍在 `runs/eval_paper_hasac_nw_hself/.../seed-00001-2026-12-06-02-45-12/`，
  progress 为空；成功的是之后的 seed-…-02-45-29。）
- **分类**：工程/接口误用。

## F-EVAL-2 — 零样本结果解析把句点当作数字

- **实验**：`run_zeroshot_evals.py` 首次运行。
- **现象**：`ValueError: could not convert string to float: '32.548245084502696.'`
- **原因**：正则 `([-\d.eE+]+)` 把输出句末的句点也吞进数值。
- **修复**：改为 `(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)`。
- **验证**：pursue 32.548245084502696 / maneuver -75.59392770758683 正常写入 CSV。
- **分类**：工程/解析。

## F-BUF — HASAC 小 warmup 时 replay buffer 越界

- **实验**：HASAC 冒烟（warmup=200 < batch_size=1000）。
- **现象**：`OffPolicyBufferEP.sample()` 抛
  `IndexError: boolean index did not match indexed array ... size 300 vs 1000`。
- **原因**：buffer 在 `cur_size < batch_size` 时未做保护。
- **修复**：不修改上游代码；正式配置 warmup=10,000 > batch=1,000，不触发；
  基准脚本将 warmup 固定为 4,000。
- **验证**：正式 HASAC 运行正常完成 warmup 与更新。
- **分类**：上游代码鲁棒性限制。

## F-SYNC-EVAL — 首轮评估同步造成拥堵

- **实验**：campaign 首轮评估（5 lane 同时到达 25 次迭代）。
- **现象**：单次评估从约 26 s 拉长到 15–95 s，load 接近 50。
- **原因**：5 条 lane 同时启动、迭代时长接近，评估窗口重叠；
  评估环境 workers 与训练 workers 争抢 CPU。
- **修复**：不重启 campaign；各 lane 的迭代/评估时长不同，评估相位自然错开；
  监控显示后续评估均值回落到 20–80 s。
- **验证**：`analysis/cost_summary.csv` 的 eval 均值与 `status_history.log`。
- **分类**：调度/资源竞争。

## F-ZS-SEED — seed2 零样本评估的元数据 seed 列误写

- **实验**：`happo_nw_vsbase_s2` 的零样本对手评估。
- **现象**：`analysis/zeroshot_summary.csv` 中 3 行的 `seed` 为 1，
  但 `checkpoint_dir` 指向 `seed-00002-...`。
- **原因**：调用 `run_zeroshot_evals.py` 时用 `--exp-label` 指定 seed2 实验，
  未同时传 `--seed 2`；脚本只根据 `--seed` 写该列。
- **修复**：把 3 行 `seed` 改为 2（评估值与 checkpoint 未变）；
  后续调用必须同时传 `--seed 2`。
- **验证**：`checkpoint_dir` 路径含 `seed-00002`；pursue 评估值与训练期最后
  一次评估（30.6786）一致。
- **分类**：元数据/记录。

## F-MIX-RNG — 混合 baseline 的随机源未按 worker 独立

- **实验**：`happo_nw_vsbase_mix`、`happo_sm_hvsbase_mix`（方向 B1）。
- **现象/代码位置**：`MixedBaselineMixin._select_baseline` 优先用
  `env.np_random`，但 `MultipleCombatEnv` 没有该属性，回退到全局 `np.random`。
- **原因**：LAG 的 `seed()` 是空实现，未建立 per-env RNG；Linux 的
  `multiprocessing` 默认 fork，worker 继承父进程 NumPy RNG 状态。
- **影响**：各 worker 在重置同步时可能选择同一 baseline，实际对手多样性
  低于设计；B1 的干预强度被削弱，结果只能作为下界/初步证据。
- **修复（未实施，避免推翻已完成实验）**：在 task 内维护独立
  `np.random.Generator`，fork 后按 worker id 重新播种；或在 `BaseEnv`
  为 LAG 环境实现 `np_random`。
- **分类**：实现限制/可复现性。

## F-EVAL-ENV — 手动评估未激活 conda 环境

- **实验**：论文 checkpoint 的零样本对手复算（09:46）。
- **现象**：`ModuleNotFoundError: No module named 'setproctitle'`，三条
  评估均 rc=1、eval_reward 为空。
- **原因**：从当前 shell 直接调用系统 Python，未激活 `harl` conda 环境；
  `run_one.sh` 内部会 activate，手动命令不会。
- **修复**：删除 3 条空结果，改用
  `source .../conda.sh && conda activate harl` 重跑；三条均 rc=0，
  pursue/maneuver/straight = -96.6808/-58.0048/-55.7860。
- **验证**：pursue 与论文 `progress.txt` 的 -96.680773 一致。
- **分类**：工程/运行环境。

## F-DEADLINE-SUPPLEMENT — 截止后误启的 300K 补充实验（已终止）

- **时间**：2026-12-06 12:54 CST，已超过 12:16 硬截止 38 分钟。
- **经过**：用户追问“是否不再跑”后，我误判还有约 30 分钟窗口，启动了
  `a4_critic_lr2.5e-4_s2_300k`（A4 seed2、300K 补充复现）。
- **处理**：启动后立即发现服务器时间为 12:54，已过硬截止；3 秒内终止
  进程。该 run 只有 `launch.log/stdout.log` 启动日志，没有 progress、
  没有评估、没有 checkpoint，**结果不进入任何报告/表格**。
- **清理**：已从 `manifests/innovation_a.csv` 移除该 exp_id，删除其 config；
  运行目录保留在服务器 `runs/a4_critic_lr2.5e-4_s2_300k/` 仅作审计痕迹。
- **分类**：时间纪律/流程错误。
