# 本次复现的故障 / 修复 / 审计记录（ICLR 2024 Fig.10(c)）

格式：现象 / 原因 / 代码位置 / 修复 / 验证 / 分类。

## F-GPU-MEM-BUG：MultiDiscrete 熵计算广播导致单进程占用 ~15.8 GB GPU 显存

- **现象**：MAPPO 单算法 benchmark 运行约 4 分钟后，`nvidia-smi` 显示单进程
  `mappo-lag-mappo_solo_20t` 占用 15,824 MiB（24.5 GB 显存的 64%），GPU 利用率仅 1–2%；
  100K 步迭代 `train_s≈1.27 s`。若三个算法同时在同一张 1×RTX 4090D 上运行会 OOM。
  初次探测 20 train + 10 eval subprocess 创建只占 4 MiB；模型初始化后约 392 MiB；
  显存尖峰只出现在 PPO 更新阶段（`torch.cuda.max_memory_allocated` 9,283 MiB，
  `max_memory_reserved` 15,390 MiB）。
- **原因**：`harl/models/base/act.py` 的 `ACTLayer.evaluate_actions` 的 MultiDiscrete
  分支中，`FixedCategorical.entropy()` 返回形状 `(B,)`，而 `active_masks` 形状为
  `(B, 1)`，直接相乘广播成 `(B, B)`；随后 3 个动作维的 `dist_entropy` 在 `dim=-1`
  拼接为 `(B, 3B)`。对 MAPPO/HAPPO LAG 配置，`share_param_train` 把 2 个 agent 的
  mini-batch 拼接后 `B=20,000`，单次临时张量 `20,000 × 60,000 × 4 B ≈ 4.8 GB`，
  多次迭代触发 caching allocator 保留 ~15.4 GB。上游
  `PKU-MARL/HARL@099d29e` 的 `harl/models/base/act.py` 与此代码完全一致，属上游 bug。
  LAG 动作空间是 `MultiDiscrete([3,5,3])`，且 `use_policy_active_masks=True`，必然触发。
- **对训练数学的影响**：本次 MAPPO/HAPPO 官方配置（issue #26、Table 19）
  `entropy_coef = 0`，policy loss 为 `policy_loss - dist_entropy * entropy_coef`。
  `dist_entropy` 分支仍构造计算图并做无意义的大张量运算，但其梯度系数为 0，对
  actor/critic 参数更新无贡献；只影响显存、训练时间和日志中 `dist_entropy` 的数值。
  HASAC 走 `StochasticMlpPolicy.forward/get_logits`，不经过该 `evaluate_actions`
  分支，不受此 bug 影响。
- **代码位置**：`harl/models/base/act.py` 第 126–130 行（修改前），
  `harl/models/base/distributions.py::FixedCategorical.entropy`（PyTorch 继承实现）。
- **修复**：最小改动，仅将熵 `unsqueeze(-1)` 对齐 `active_masks`：
  `(action_distribution.entropy().unsqueeze(-1) * active_masks) / active_masks.sum()`；
  增加注释指向本记录。未改奖励、环境、更新顺序、任何超参数。
- **验证**：
  1. 单元形状验证：`Categorical(logits=zeros(40000,5)).entropy().shape == (40000,)`；
     修复后乘积为 `(B,1)` 而非 `(B,B)`。
  2. 数学等价性验证（MAPPO，seed=1，10M 配置，`num_env_steps=20000`，
     `eval_interval=1`，`use_eval=False`，保存首次更新后的模型）：
     - 修复前：`train_s = 1.322 s`，模型目录
       `logs/probe_orig/.../seed-00001-2026-12-17-03-44-42/models/`；
     - 修复后：`train_s = 0.676 s`，模型目录
       `logs/probe_fix/.../models/`；
     - 对 `actor_agent0.pt`、`actor_agent1.pt`、`critic_agent.pt` 全部 state_dict 张量
       逐元素比较：`maxdiff = 0.0`、`torch.equal == True`（完全一致，bitwise identical）。
  3. 修复后 GPU 显存回到 ~0.4 GB 量级，允许三算法并发。
- **分类**：上游实现 bug（`F-GPU-MEM-BUG`）；最小修复 + 等价性验证后用于正式实验；
  记录在 `hyperparameter_audit.md` 与 `README.md` 的代码差异说明中。
- **已知限制**：若将来把 `entropy_coef` 设为非零，修复前日志中的 `dist_entropy`
  与梯度都不正确；本次 `entropy_coef=0` 不受影响。HAPPO 使用同一代码路径，
  同样 `entropy_coef=0`，修复对其 actor/critic 更新数学等价（未单独重复 1-iter 对比，
  但同一函数、同一 `entropy_coef=0` 逻辑；已知限制记录于此）。

## F-LAG-SEED：`LAGEnv.seed()` 为空实现

- **现象**：`harl/envs/lag/lag_env.py` 中 `def seed(self, seed): pass`，
  `make_train_env` / `make_eval_env` 传入的 `seed + rank*1000` 被丢弃。
- **原因**：上游 LAG 封装未把 seed 传给 JSBSim 环境；`MultipleCombatEnv` 的
  `reset` 使用 YAML 固定初始状态（不使用 `np_random`），`pursue` baseline 为确定性。
- **代码位置**：`harl/envs/lag/lag_env.py:42-43`；
  `harl/utils/envs_tools.py` 的 `make_train_env`/`make_eval_env`；上游 HARL main 同样如此。
- **处理**：不修改环境逻辑（避免改变轨迹/奖励）。训练随机性由
  `harl/utils/envs_tools.py::set_seed` 控制 Python random、NumPy、PyTorch CPU/CUDA；
  环境 reset 固定、baseline 确定性、eval 策略确定性。
- **验证**：同 seed=1、同动作序列在本仓库与上游 HARL main 的 obs/reward 逐步一致
  （5 步 reward 完全一致，见 `hyperparameter_audit.md` §3）；同配置 seed=1 的两次
  1-iteration probe（修复前后数学等价性测试）产生完全相同的 actor/critic 参数，
  说明环境 + 采样在 seed=1 下可复现（在该 20K 步范围内）。
- **分类**：上游实现缺口 + 协议限制记录（`F-LAG-SEED`），不影响本任务确定性环境轨迹。

## F-CONFIG-CONFLICTS：论文与官方 LAG 配置的已知冲突（非故障）

- 详见 `hyperparameter_audit.md`：Table 19 batch size 4000 vs issue #26 的
  20 threads×1000、mini-batch 2；Table 4 policy update frequency 2 vs HARL HASAC
  默认 1；target_entropy 公式差异；torch_threads 4 vs 本次 2（性能适配）；
  seed 0 vs 任务要求 seed 1。均记录来源与最终选择，不混淆。

## F-AUDIT-TABLE4：PDF 表格抽取混排导致 HASAC `use_huber_loss/use_valuenorm` 初版选错默认

- **现象**：初版 `hyperparameter_audit.md` 用 pypdf 默认文本抽取阅读 Table 4，把
  其他域表（Tables 5/7/13/17）中的 `use huber loss False / use valuenorm False` 误归到
  Table 4，并因此对 HASAC 采用了 HARL `hasac.yaml` 默认的
  `use_huber_loss=True, use_valuenorm=True`；同时初版未注意到论文四张域表都写 False。
- **原因**：pypdf 默认 extraction 读取顺序把 Table 4 的排版列与后续页面表格文字串在一起；
  未用 layout 模式按坐标读取，也未核对官方 `tuned_configs/**/hasac/config.json`。
- **更正**：
  1. 用 `pypdf` `extraction_mode="layout"` 复核第 38–41 页，确认 Table 4 真实内容
     （不含 use_huber_loss/use_valuenorm），并核对 Table 18 的 8 项 LAG HASAC 参数。
  2. 统计官方 `tuned_configs` 33 个 HASAC 配置：dexhands/mamujoco/MPE 共 25 个为
     `use_huber_loss=false, use_valuenorm=false`；SMAC 8 个为 `true, true`（与论文
     Table 13 冲突，记录在 `hyperparameter_audit.md` §2.5）。
  3. 修改 `scripts/make_configs.py` 并重新生成 `configs/hasac_seed1.json`：
     `use_huber_loss=False, use_valuenorm=False`（论文所有域表一致的 HASAC 值；
     LAG Table 18 未列，按此推断，来源 E 记录）。修改发生在 HASAC 正式训练启动之前，
     未使用旧配置训练任何步数（仅此前的配置生成/审查）。
- **验证**：`configs/hasac_seed1.json` 中两项为 false；`mappo/happo` 配置未变；
  修正后的 SHA256 记录在 launch.log。HASAC benchmark 与正式训练均将使用修正版配置。
- **分类**：审计流程错误/判断更正（`F-AUDIT-TABLE4`）；已按 CLAUDE.md 写明原判断与更正。

## F-VALUENORM-SAVE：GPU 上 ValueNorm 的 `state_dict()` 为空，检查点未保存归一化统计

- **现象**：MAPPO probe 保存的 `value_normalizer.pt` 大小 1379 B，`torch.load` 得到空
  `OrderedDict()`。
- **原因**：`harl/common/valuenorm.py` 在 `__init__` 中
  `self.running_mean = nn.Parameter(torch.zeros(input_shape), requires_grad=False).to(**self.tpdv)`。
  在 CUDA 上 `.to(device)` 返回普通 `torch.Tensor` 而非 `nn.Parameter`，导致属性不再
  注册为参数（CPU 上返回 Parameter，state_dict 正常）。因此 GPU 训练的 ValueNorm
  统计量仍作为普通张量原地更新、训练中正常生效，但 `state_dict()` 为空，
  `save()` 写出空文件，`restore()` 也无统计可恢复。
- **影响**：本次 MAPPO/HAPPO 的 `use_valuenorm=True` 训练过程不受影响；但检查点中
  `value_normalizer.pt` 无有效统计量，进一步说明 HARL checkpoint 不是完整可续训状态。
  HASAC 按审计更正使用 `use_valuenorm=False`，不涉及此项。
- **代码位置**：`harl/common/valuenorm.py:28-36`；上游 HARL main 相同。
- **处理**：不修改（避免改变官方训练数值/恢复语义），仅在检查点限制与报告中记录。
- **分类**：上游实现缺陷/检查点缺口（`F-VALUENORM-SAVE`）；不影响本次训练结果。

## F-STAGER-RC：`exit_code` 写成 `RC=0` 导致 stager/watchdog 误判 MAPPO 失败

- **现象**：MAPPO 于 12:24:26 正常完成 10M（`exit_code` 文件内容为 `RC=0`）；
  12:24:43 `stage2_stager.py` 打印 `MAPPO exited rc=RC=0; not launching HAPPO` 并退出，
  `watchdog.py` 打印 `ERROR nonzero exit_code: {'mappo': 'RC=0'}` 并退出，导致 HAPPO
  未按计划自动启动、watchdog 失去截止保护（HASAC 仍正常运行）。
- **原因**：`scripts/run_train.sh` 以 `echo "RC=$RC" > $LOGDIR/exit_code` 写入结果，
  而 `stage2_stager.py` / `watchdog.py` 直接把文件内容与字符串 `"0"` 比较。
- **修复**：两个脚本增加解析 `if rc.startswith("RC="): rc = rc[3:]`；语法检查通过。
  因运行中的 stager 已读取旧代码，手动用同一 `scripts/run_train.sh happo` 启动 HAPPO
  （`logs/happo/launch.log` 记录 config SHA256 `84b728b5...`、git SHA `e2d9cdc`、
  start `2026-12-17T12:26:13+08:00`），并在 `logs/formal_launch.log` 记录
  `stage2_happo_launched=...`；同时以修复后的脚本重启 watchdog（pid 55354）。
  `renice_happo_when_launched.py` 于 12:26:22 自动对 31 个 HAPPO 进程 nice=3 并 pin 到
  CPUs 0–13（HASAC 主进程保留 14–15）。
- **验证**：HAPPO 31 个进程存活、`runner_init` 写入 `logs/happo/profile.jsonl`；
  monitor 恢复跟踪 HAPPO；`logs/renice_scheduling.log` 有 HAPPO 调度记录；watchdog 存活。
  MAPPO 已完成的 10M 结果与最终 checkpoint `step_10000000` 不受影响；HAPPO 启动延迟约
  1.8 分钟（MAPPO 12:24:26 结束→HAPPO 12:26:13 启动）。
- **分类**：复现 harness 脚本解析 bug（`F-STAGER-RC`）；已修复代码并记录。
