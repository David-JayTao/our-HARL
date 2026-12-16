# ICLR 2024 HASAC Figure 10(c) 超参数与协议审计

日期：2026-12-17
目标论文：*Maximum Entropy Heterogeneous-Agent Reinforcement Learning*，ICLR 2024
（arXiv:2306.10715v6，本地副本 `reference/hasac_2306.10715v6.pdf`）。

## 0. 资料来源与分级

- **A（论文明确给出）**：arXiv:2306.10715v6 正文/附录 Table 4、Table 18、Table 19、
  §H.2.6、Figure 10(c)。
- **B（官方仓库对应配置）**：`PKU-MARL/HARL` 当前 `main`（commit
  `099d29e729a0d5796e141aaac2e862bd25ae0db7`，2026-11-14）的
  `harl/configs/algos_cfgs/{mappo,happo,hasac}.yaml`、`harl/configs/envs_cfgs/lag.yaml`
  与 `harl/envs/lag/JSBSim/configs/2v2/NoWeapon/vsBaseline.yaml`；以及
  `tuned_configs/**/hasac/config.json` 中作者随论文/代码发布的 33 个 HASAC tuned 配置
  （git 历史：`a27a891` add hasac configs、`5e4f7cf` Update hasac config）。
- **C（官方作者补充说明）**：GitHub issue #26
  <https://github.com/PKU-MARL/HARL/issues/26> 中 `guazimao` 于 2024-01-16 的回复，
  给出了 Figure 10(c) 的 MAPPO 与 HAPPO 完整 JSON 配置（task
  `2v2/NoWeapon/vsBaseline`、10M steps）。
- **D（当前实现默认值）**：上述 HARL 仓库 YAML / runner 代码默认值。
- **E（无法确认，合理推断）**：论文与作者回复均未给出、只能按官方实现默认值采用的项。

## 1. 任务识别（A/B/C/D）

- 论文 §H.2.6：*"a novel cooperative non-weapon task where two agents collaborate to
  combat two opponents controlled by the built-in AI. Specifically, the agents are trained
  to fly towards the tail of their opponents and maintain a suitable distance."*
- Issue #26 作者回复：`env_args = {"scenario": "MultipleCombat", "task": "2v2/NoWeapon/vsBaseline"}`。
- HARL `2v2/NoWeapon/vsBaseline.yaml`：`task: hierarchical_multiplecombat_vs_baseline`；
  受控飞机为两架 Red（A0100/A0200），两架 Blue（B0100/B0200）由 `baseline_type: pursue`
  的规则 AI 控制；`use_baseline: true`；高层离散动作 `MultiDiscrete([3,5,3])`
  （Δaltitude/Δheading/Δvelocity），低层由固定 `baseline_model.pt` 执行。
- 环境观测：每个 RL agent obs=27，share_obs=108（全局可观测，issue #22 作者确认 LAG
  globally observable）；两个 agent 的奖励均为红队平均奖励（同队共享）。
- 奖励配置（B，官方 YAML）：`PostureReward_scale 15`、`PostureReward_potential true`、
  `orientation_version v2`、`range_version v3`、`AltitudeReward_safe_altitude 4.0`、
  `danger_altitude 3.5`、`Kv 0.2`、`RelativeAltitudeReward_KH 1.0`；终止 `max_steps 1000`、
  `sim_freq 60`、`agent_interaction_steps 12`（每 env step 0.2 s）。

## 2. 逐项超参数与来源

### 2.1 三个算法共同/环境相关

| 参数 | 最终采用值 | 来源 | 说明 |
|---|---:|---|---|
| env/scenario | MultipleCombat | C/B | issue #26 + 官方 yaml |
| task | 2v2/NoWeapon/vsBaseline | C | 对应 hierarchical 2-agent cooperative non-weapon |
| num_env_steps | 10,000,000 | A/C | 论文 Figure 10 x 轴到 1e7；issue #26 |
| seed | 1 | 任务要求 | issue #26 示例用 seed=0；本次按用户要求固定 seed=1，记录为差异 |
| episode_length (PPO) | 1000 | C/B | issue #26；env `max_steps=1000` |
| n_rollout_threads | 20 | A/B/C | Table 18/19 与 issue #26 |
| eval_interval (PPO) | 25 iterations | C/B | = 25×20×1000 = 500,000 env steps；issue #26 |
| eval protocol (PPO) | 20 episodes, 10 threads | C/B | issue #26；HARL 默认 |
| eval_interval (HASAC) | 10000 iterations | D/E | paper 未列；HARL hasac.yaml 默认；=200,000 env steps（另加 warmup 10K） |
| eval protocol (HASAC) | 40 episodes, 20 threads | D/E | paper 未列；HARL hasac.yaml 默认 |
| hidden_sizes | [256, 256] | A/C/B | Table 4/19、issue #26；覆盖 HARL PPO 默认 [128,128] |
| activation_func | relu | A/B | Table 4；HASAC final activation tanh |
| actor/critic lr | 5e-4 / 5e-4 | A/C/B | Tables 18/19、issue #26 |
| gamma | 0.99 | A/C/B | Tables 18/19、issue #26 |
| use_linear_lr_decay | False | A/C/B | Table 4/19、issue #26 |
| use_proper_time_limits | True | A/C/B | Table 4、issue #26 |
| use_valuenorm | MAPPO/HAPPO: True；HASAC: False | C(B) / A(B, 域内表) / E | PPO issue #26 显式 True；HASAC LAG Table 18 未列，但论文 Bi-DexHands/ MAMuJoCo/ SMAC/ MPE 四张域表（Tables 5/7/13/17）均写 False，官方 `tuned_configs` 中 dexhands/mamujoco/MPE 共 25 个 HASAC 配置全部 False（SMAC 8 个为 True，与论文 Table 13 冲突）；HARL `hasac.yaml` 默认 True。最终 HASAC 采用 False，见下节来源与冲突说明 |
| use_policy_active_masks | True | B/C | issue #26 / hasac.yaml 默认 |
| torch_threads | 2 | D/性能偏差 | 论文/issue 为 4；当前 16 核，先设 2 并由 benchmark 确认；仅性能，不改算法 |
| CUDA deterministic | True | B/C | 官方 yaml / issue #26 |

### 2.2 MAPPO

| 参数 | 最终值 | 来源 | 说明 |
|---|---:|---|---|
| share_param | True | C/B | issue #26；mappo.yaml 默认 True |
| fixed_order | True | C/B | issue #26；mappo.yaml 默认 True |
| ppo_epoch | 5 | A/C | Table 19 / issue #26 |
| critic_epoch | 5 | A/C | Table 19 / issue #26 |
| actor_num_mini_batch | 2 | A/C | Table 19 / issue #26 |
| critic_num_mini_batch | 2 | A/C | Table 19 / issue #26 |
| clip_param | 0.05 | A/C | Table 19 / issue #26 |
| entropy_coef | 0 | A/C | Table 19 / issue #26 |
| value_loss_coef | 1 | C/B | issue #26 / 默认 |
| gae_lambda | 0.95 | C/B | issue #26 / 默认 |
| huber_delta / use_huber_loss | 10.0 / True | C/B | issue #26 / 默认 |
| max_grad_norm | 10.0 | C/B | issue #26 / 默认 |
| use_clipped_value_loss / use_gae | True / True | C/B | issue #26 / 默认 |
| action_aggregation | prod | C/B | issue #26 / 默认 |
| batch size | 实际每迭代 20,000 transitions；mini-batch 10,000 | C vs A **冲突** | Table 19 写 batch size 4000，但 issue #26 LAG 配置为 20 threads × episode_length 1000、mini-batch 2；采用 issue #26（LAG 专用），冲突记录在此 |

### 2.3 HAPPO

与 MAPPO 相同，除：

| 参数 | 最终值 | 来源 |
|---|---:|---|
| share_param | False | C/B（issue #26；happo.yaml 默认） |
| fixed_order | False | C/B（issue #26；happo.yaml 默认） |

### 2.4 HASAC

| 参数 | 最终值 | 来源 | 说明 |
|---|---:|---|---|
| rollout threads | 20 | A/B | Table 18 |
| batch_size | 1000 | A/B | Table 18 / hasac.yaml |
| actor_lr / critic_lr | 5e-4 / 5e-4 | A/B | Table 18；覆盖历史 LAG 配置的 1e-3 |
| gamma | 0.99 | A/B | Table 18 |
| n_step | 10 | A | Table 18；覆盖 hasac.yaml 默认 20 |
| auto_alpha | True | A | Table 18；覆盖 hasac.yaml 默认 False |
| alpha_lr | 3e-4 | A | Table 18 |
| target_entropy | 由 HARL 代码计算（MultiDiscrete [3,5,3] 下每 agent ≈ 1.077） | A/D **冲突** | Table 4 写 -dim(A_i)；HARL runner 对 MultiDiscrete 用 `-0.98*ln(1/prod(shape))`，shape=(3,) → 1.077；不改核心代码，记录 |
| buffer_size | 1e6 | A/B | Table 4 / hasac.yaml |
| polyak (tau) | 0.005 | A/B | Table 4 |
| warmup_steps | 1e4 | A/B | Table 4 |
| train_interval | 50 | A/B | Table 4 |
| update_per_train | 1 | A/B | Table 4 / hasac.yaml；注意 HARL 实现 `update_num = update_per_train × train_interval = 50`，每 50 loops 做 50 次 train()（~1 次/loop，batch=1000），10M 共 500,000 次更新；文档/估算按此实际语义 |
| policy update frequency | 1（runner 默认） | B/D vs A **冲突** | Table 4 写 2（混合 HASAC/HATD3 表，含 HATD3 专用项 policy noise/noise clip）；HARL hasac.yaml 与所有官方 HASAC tuned config 均未设置 `policy_freq`，runner 默认 1。采用默认 1，记录冲突 |
| final_activation_func | tanh | A/B | Table 4 |
| use_huber_loss / huber_delta | False / 10.0（delta 不生效） | A/B/E | 论文 Tables 5/7/13/17 对 HASAC 均明确写 false（LAG Table 18 未列）；官方 `tuned_configs` 的 dexhands/mamujoco/MPE 25 个配置为 false（SMAC 8 个为 true，与论文 Table 13 冲突）；HARL hasac.yaml 默认 True。最终采用 False，见 §2.6 |
| use_valuenorm | False | A/B/E | 同 use_huber_loss：论文四张域表均为 False，非 SMAC tuned 配置为 False，HARL hasac.yaml 默认 True；LAG Table 18 未列，最终采用 False |
| use_policy_active_masks | True | B | hasac.yaml 默认 / issue #26 PPO 同项 |
| share_param / fixed_order | False / False | B | hasac.yaml 默认 |
| exploration noise | N/A | — | Table 4 的 policy noise/noise clip 仅 HATD3 使用；HASAC actor 不加动作噪声（最大化熵通过随机策略） |

### 2.5 其余未在表中列出的实现默认值（D，完整记录）

以下键均由 HARL 官方默认 yaml / 生成脚本写入完整配置，对三算法均适用或明确不适用：

| 参数 | 值 | 适用 | 说明 |
|---|---:|---|---|
| 优化器 | Adam (eps=1e-5, weight_decay=0) | 三算法 | `model.opti_eps=1e-5`, `weight_decay=0`；HASAC 使用 Adam 默认 eps |
| 网络初始化 | orthogonal_, gain=0.01 | 三算法 | 输出层 gain=0.01；隐含层按激活函数 gain；LayerNorm 在 MLP 每层后与 feature norm |
| use_feature_normalization | True | 三算法 | MLPBase 输入 LayerNorm |
| 循环网络 | use_recurrent_policy=False, use_naive_recurrent_policy=False, recurrent_n=1 | 三算法 | MLP 策略/价值网络；`data_chunk_length=10` 不生效 |
| std_x_coef / std_y_coef | 1 / 0.5 | 仅 Box 适用 | LAG 动作为 MultiDiscrete，不使用 DiagGaussian |
| final_activation_func | tanh | HASAC | Table 4；MAPPO/HAPPO 的 StochasticMlpPolicy 不使用 |
| use_policy_active_masks | True | 三算法 | issue #26 / hasac.yaml / 全部 tuned configs |
| use_proper_time_limits | True | 三算法 | Table 4 / issue #26 |
| render | use_render=False, render_episodes=10 | 三算法 | 仅训练/评估，不渲染 |
| logger | log_dir 由运行时 `--log_dir` 指定 | 三算法 | HARL 在 run_dir 写入 `config.json` 与 TensorBoard |
| share_param / fixed_order | MAPPO True/True；HAPPO False/False；HASAC False/False | — | Table 19 / issue #26 / hasac.yaml |
| policy_freq | 1 | HASAC | 配置未设置，runner 默认 1（见 §2.4 冲突） |
| alpha | 0.001（配置保留） | HASAC | `auto_alpha=True` 时不使用，实际由 log_alpha 自动调节（初始 alpha=exp(0)=1.0） |
| target_entropy | 代码计算：每 agent +1.077（ln3×0.98） | HASAC | 论文 Table 4 写 -dim(A_i)；HARL 对非 Box 用最大熵启发式；记录冲突，不改代码 |
| eval protocol | PPO: 20 eps/10 threads @ 25 iters；HASAC: 40 eps/20 threads @ 10000 loops | — | 评估确定性；eval 环境 reset 固定 |

### 2.6 审计更正：Table 4 / 域表 / 默认值的冲突与最终选择

- **更正记录**：初版审计用 pypdf 默认纯文本提取 PDF，Table 4 文本与后续/其他表格
  串行混杂，误以为 Table 4 列有 `use_huber_loss False / use_valuenorm False` 并同时把
  HASAC 的这两项按 HARL `hasac.yaml` 默认设成 True。用 `extraction_mode="layout"`
  复核第 38–41 页后确认：
  - Table 4（H.3.1，common HASAC/HATD3）实际 14 行参数为：proper time limits True、
    warmup steps 1e4、activation ReLU、final activation Tanh、buffer size 1e6、
    polyak 0.005、hidden sizes [256,256]、update per train 1、train interval 50、
    target entropy -dim(A_i)、policy noise 0.2、noise clip 0.5、policy update
    frequency 2、linear lr decay False；其中 policy noise/noise clip 属 HATD3，
    HASAC 不使用；HARL `hasac` runner 有 `policy_freq` 参数但官方 tuned 配置均未设置，
    runner 默认 1。
  - 域表 Tables 5/7/13/17（Bi-DexHands/MAMuJoCo/SMAC/MPE）均列
    `use huber loss False`、`use valuenorm False`；Table 18（LAG HASAC）只列 8 项
    （rollout threads 20、batch_size 1000、critic lr 5e-4、gamma 0.99、actor lr 5e-4、
    n_step 10、auto alpha True、alpha lr 3e-4），未列这两项。
  - 官方 `tuned_configs` 的 33 个 HASAC 配置：dexhands 9 + mamujoco 10 + MPE 6 共 25 个
    `use_huber_loss=false, use_valuenorm=false`；SMAC 8 个为 `true, true`（与论文
    Table 13 写 False 冲突）；所有 33 个都未设置 `policy_freq`（runner 默认 1）。
  - HARL `hasac.yaml`（当无 tuned config 时的默认）为 `use_huber_loss: True,
    use_valuenorm: True`。
- **最终选择（HASAC）**：`use_huber_loss=False, use_valuenorm=False`。理由：论文中
  所有明确报告这两项的 HASAC 域表均为 False，官方非 SMAC tuned 配置也一致为 False；
  LAG Table 18 未列时按论文一致的 HASAC 方案取 False，而非无 tuned 配置的 yaml 默认。
  冲突（SMAC tuned 配置 True vs 论文 Table 13 False；LAG 表缺失）在此记录。
- **未改动项**：`use_policy_active_masks=True`（hasac.yaml 默认、SMAC 表 true、所有
  tuned 配置 true）；`auto_alpha=True`（Table 18）；`n_step=10`（Table 18 覆盖默认 20）；
  `policy_freq=1`（runner 默认，Table 4 的 2 可能含 HATD3 共享项，且官方 tuned 均未设）。
- **config 版本**：修改后 `configs/hasac_seed1.json` SHA256 变化；
  `configs/mappo_seed1.json`、`configs/happo_seed1.json` 不变。正式训练使用修改后的
  config；已写入 `failures.md` 的审计更正记录（F-AUDIT-TABLE4）。

## 3. 种子与随机性审计

- HARL `examples/train.py` 的 `set_seed`（`harl/utils/envs_tools.py`）设置
  `random.seed`、`np.random.seed`、`PYTHONHASHSEED`、`torch.manual_seed`、
  `torch.cuda.manual_seed(_all)`；`init_device` 设置 cuDNN deterministic。
- 动作空间 `MultiDiscrete` 在 `off_policy_base_runner` 中调用 `action_spaces[agent_id].seed(seed+agent_id+1)`。
- `LAGEnv.seed()` 是空实现（`harl/envs/lag/lag_env.py: def seed(self, seed): pass`），
  `make_train_env` 调用 `env.seed(seed + rank*1000)` 被丢弃。
- 但 `MultipleCombatEnv`（2v2 任务）的 reset 使用 YAML 中的固定初始状态，不使用
  `np_random`；`pursue` 规则 baseline 与评估策略均为确定性实现。因此 env seed 空实现
  不改变本任务的环境轨迹；训练随机性来自策略采样与网络初始化（torch RNG，已 seed=1）。
- **验证**：用相同固定动作序列分别在本仓库与上游 HARL main 运行 `2v2/NoWeapon/vsBaseline`，
  5 步 obs/reward 一致（reward：0.3316115, -0.0731205, 0.2342095, 0.1215007, 0.0279442）。
- 评估阶段 PPO 用 `deterministic=True`，HASAC `get_actions(add_random=False)`；
  LAG reset 固定，因此 20/40 个评估回合是同一确定性轨迹的重复，没有回合级方差。
  单 seed 曲线不含跨 seed 方差；论文 Figure 10(c) 的阴影来自作者 ≥4 seeds（§H.3.1），
  本次不绘制、也不伪造阴影。

## 4. 与 2025 LAG 技术报告配置的区别（不得混用）

历史 `experiments/2026-12-06/` 配置来自 2025 技术报告（episode_length=100、
n_rollout_threads=12、hidden=[128,128]/[256,128]、clip=0.2、entropy=0.01、
HASAC n_step=20/auto_alpha=False 等），**不用于本次 ICLR 复现**；本次新建
`configs/{mappo,happo,hasac}_seed1.json`，不覆盖历史配置与结果。

## 5. 算法版本说明

- HARL main 在 2024-10-08 的 commit `28af7bd`（Fix entropy calculation bug）只修改
  `harl/models/base/act.py` 中 Discrete/Box 分支的 `active_masks.squeeze(-1)`；
  LAG 的 MultiDiscrete 分支走另一段代码，不受该修复影响。
- 论文 §H.3.1 说明其训练使用 ≥4 个 seed；本次任务要求 seed=1，属单 seed 初步复现证据。

## 6. 代码差异（相对上游 HARL main `099d29e` 与基线 `ec8eb04`）

- 与上游 `harl/` 的差异：profiling 计时插桩（`harl/utils/profiler.py` 与 runners 中
  计时记录，纯测量）、env worker 内 `torch.set_num_threads(1)`（性能，不改结果）、
  2025 LAG 扩展任务文件（`vsBaselineManeuver/Mix/Straight`、mixed task；本次任务不使用）、
  `off_policy_base_runner.py` 中 `np.int -> np.int32`（仅 episode 长度数组，无算法影响）、
  以及本次最小修复 `harl/models/base/act.py` MultiDiscrete 熵广播 bug
  （F-GPU-MEM-BUG；`entropy_coef=0` 下 1-iteration 参数 bitwise identical）。
- `2v2/NoWeapon/vsBaseline` 的任务类 `multiplecombat_vs_baseline_task.py` 与上游完全一致；
  基类 `multiplecombat_task.py` 虽因 2025 移植存在差异，但 vsBaseline 子类覆盖了
  `num_agents`/`load_observation_space`/`normalize_action`，行为测试的关键 obs/reward
  与上游逐步一致（§3）。
