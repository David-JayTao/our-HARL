# 代码库审计：HARL、论文官方仓库与 SEU-SRTP

日期：2026-12-06
工作分支：`repro/lag-paper-20261206`（基于 PKU-MARL/HARL `main`）

---

## 1. 三个仓库的角色

| 仓库 | 版本/来源 | 本项目角色 | 是否修改 |
|---|---|---|---|
| `PKU-MARL/HARL` | `099d29e729a0d5796e141aaac2e862bd25ae0db7`（2026-11-14） | 算法框架、runner、网络、日志、并行环境的唯一来源 | 仅移植 LAG 环境语义 + 计时打点 + numpy 2 兼容 |
| `xiaxiaoguang/LightAircraftGame` | 2025-06-16（论文首页链接，tarball） | **论文实际使用的 LAG 实现与全部实验配置/结果** | 不直接作为工作树；其 LAG 文件被移植进 our-HARL |
| `David-JayTao/SEU-SRTP` | 分支 `exp/formal-6m-20261007`，HEAD `dac565d` | 历史经验、N-v-N 扩展、性能与失败记录；**只读** | 不修改 |

我们保留官方 HARL 的完整 Git 历史，`upstream` 指向 PKU-MARL/HARL，`origin` 指向
`David-JayTao/our-HARL`，工作分支从官方 `main` 拉出。

---

## 2. 上游 HARL 与论文官方仓库的差异

### 2.1 文件级差异（排除 `data/` 与 `__pycache__`）

`diff -rq` 显示只有以下文件不同：

| 文件 | 差异性质 | 是否影响复现语义 |
|---|---|---|
| `harl/envs/lag/JSBSim/tasks/multiplecombat_task.py` | **实质性** | ✅ 是（见 2.2） |
| `harl/envs/lag/JSBSim/envs/env_base.py` | 空白行 | 否 |
| `harl/envs/lag/JSBSim/envs/multiplecombat_env.py` | 空白行 | 否 |
| `harl/runners/off_policy_base_runner.py` | `np.int` → `np.int32`（论文仓库为新版写法） | 是（numpy 2 兼容） |
| `harl/runners/on_policy_ha_runner.py` | 空白行 | 否 |
| `harl/algorithms/actors/mappo.py` | 空白行 | 否 |
| `harl/common/base_logger.py` | 论文仓库额外写 `trainloss.txt`，并打印 Training Details 文本 | 仅日志 |
| `harl/configs/algos_cfgs/happo.yaml` | 超参数不同（见 2.3） | ✅ 是（预算/学习率/线程数） |
| `harl/configs/algos_cfgs/hasac.yaml` | 同上 | ✅ 是 |
| `harl/configs/envs_cfgs/lag.yaml` | 默认 task 不同 | 由 `--load_config` 覆盖，无影响 |

### 2.2 `multiplecombat_task.py` 的实质差异

| 项 | 上游 HARL main | 论文官方仓库 | 后果 |
|---|---|---|---|
| `MultipleCombatTask.num_agents` | 固定返回 2（协作任务改版） | 固定返回 4（红蓝双方） | 自博弈任务受控飞机 2 vs 4 |
| `load_observation_space` | `9 + (n-1+2)*6`；share `(n+2)*obs` | `9 + (n-1)*6`；share `n*obs` | 2v2 下维度恰好都是 obs 27 / share 108；Shoot 为 33 / 132 |
| `normalize_action` | 含 `use_baseline && agent in enm_ids` 分支 | 不含（vsBaseline 由独立 task 类处理） | vsBaseline 语义一致，自博弈语义不同 |

**上游 HARL main 的自博弈配置不可直接运行（已验证）**：
`MultipleCombatEnv.step()` 遍历全部 4 架飞机，而 `BaseEnv._unpack()` 按
`num_agents=2` 只为红方解包动作，蓝方得到 `None`；`HierarchicalMultipleCombatTask.normalize_action`
不做 `None` 防护，触发：

```
TypeError: 'NoneType' object is not subscriptable
  at input_obs[0] = self.norm_delta_altitude[action[0]]
```

因此，上游 HARL main 的 `2v2/NoWeapon/HierarchySelfplay`、`2v2/NoWeapon/Selfplay`、
`2v2/ShootMissile/HierarchySelfplay` 三个自博弈配置**开箱即崩**。论文官方仓库把
`num_agents` 改回 4，并且 `results/` 中的自博弈实验确实产出 4 个 actor checkpoint，
证明论文使用的是 4-agent 自博弈版本。

### 2.3 算法配置差异（YAML 默认值）

| 参数 | 上游 HARL `happo.yaml` | 论文仓库 `happo.yaml` |
|---|---|---|
| `n_rollout_threads` | 20 | 12 |
| `num_env_steps` | 10,000,000 | 1,500,000 |
| `episode_length` | 200 | 100 |
| actor `lr` | 5e-4 | 1e-3 |

| 参数 | 上游 HARL `hasac.yaml` | 论文仓库 `hasac.yaml` |
|---|---|---|
| `n_rollout_threads` | 20 | 12 |
| `num_env_steps` | 20,000,000 | 700,000（3 个任务）/ 2,000,000（2 个 vsBaseline，见 config.json） |
| `hidden_sizes` | [256, 256] | [256, 128] |
| actor `lr` | 5e-4 | 1e-3 |

**处理方式**：不覆盖上游 YAML 的“通用默认值”语义；复现实验使用从论文仓库
`results/**/config.json` 复制出的 10 份完整配置（含 algo+env 全量参数），通过
HARL 自带的 `--load_config` 入口加载。配置副本与 SHA256 见
`experiments/2026-12-06/configs/paper/` 与 `experiments/2026-12-06/manifests/experiments.csv`。

---

## 3. SEU-SRTP 与 HARL/论文仓库的差异

### 3.1 结构对照

| 维度 | SEU-SRTP | HARL / 论文仓库 |
|---|---|---|
| 环境 API | **gymnasium** (`env_base.py`, `tasks/*.py`) | **gym** (`gym.spaces`, `gym.utils.seeding`) |
| 多智能体算法 | MAPPO、PPO（自实现） | HAPPO、HASAC 等 10 种 HARL 算法 |
| 任务调度 | `envs/JSBSim/envs/*.py` + `runner/*.py` | `harl/envs/lag/lag_env.py` + `harl/runners/*` |
| 2v2 自博弈 | `MultipleCombatTask.num_agents` **动态**（读 YAML 的飞机数 / `num_agents` 覆盖） | 论文仓库固定 4；上游固定 2 |
| N-v-N 扩展 | 已有 1v1/2v2/3v3/5v5/10v10 配置与 `scaling_*` 生成器 | 无（仅官方 1v1/2v2） |
| vsBaseline 2v2 | 无独立 task 文件；环境只分发 3 个 task | `multiplecombat_vs_baseline_task.py` 提供 3 个层次化变体 |
| 观测维度 | `9+(n-1)*6` / share `n*obs`（动态） | 论文仓库同公式（n=受控飞机数）；上游为协作改版 |
| 训练入口 | `scripts/train/train_jsbsim.py` | `examples/train.py`（`--load_config`） |
| 低层策略 | `envs/JSBSim/model/baseline_model.pt` + `BaselineActor` | 同名同结构的 `BaselineActor`（论文仓库与上游一致） |
| 日志 | 自建 `metrics.jsonl`（F3 修复）+ TensorBoard | TensorBoard + `progress.txt`；论文仓库额外 `trainloss.txt` |
| 并行采样 | 自建 `envs/env_wrappers.py` | `ShareSubprocVecEnv` / `ShareDummyVecEnv` |

### 3.2 重要事实与继承判断

1. **观测/动作的数学定义一致**。两边的 `get_obs` 都是 9 个 ego 特征 + 每个相对飞机 6 个
   特征（含 AO/TA/R/side flag），动作在非层次化任务是 4 维 MultiDiscrete[41,41,41,30]，
   层次化任务是 [3,5,3]（Shoot 再加 2）。因此 2v2 下网络输入维度相同
   （obs 27 / share 108；Shoot 33 / 132），这解释了为什么论文仓库与上游 HARL 的
   checkpoint 能互换加载。
2. **不允许直接覆盖上游 LAG 源码**的约束仍然有效：本项目的移植是**只替换论文仓库与上游
   有实质差异的 `multiplecombat_task.py`**（另两份文件仅空白差异，为保持与论文仓库逐字节
   一致也一并复制），并在 git 历史与本文档中记录来源。未来如果要把 SEU-SRTP 的
   N-v-N 动态 `num_agents` 移植进来，必须单开分支、单开配置、单独测试，不并入论文复现路径。
3. **SEU-SRTP 的可继承经验**：
   - 环境数据子模块缺失会导致 F16 气动数据加载失败（F1）；本仓库已初始化 `data` 子模块。
   - 关闭 wandb 后诊断量会静默丢失（F3）；本仓库不使用 wandb，指标由 TensorBoard +
     `progress.txt` + 自建 `profile.jsonl` 承载。
   - 官方 `.sh` 的 `--clip-params` 拼写错误会被 `parse_known_args` 静默忽略（F4）；
     本项目统一通过 `--load_config` 与显式 CLI 覆盖，启动器会校验配置 SHA256。
   - 并发实验会显著降低单 run FPS，但提升总吞吐（F7/F8）；本项目的调度以
     **aggregate env-steps/s** 为目标，见 `docs/hardware_benchmark.md`。
   - 10v10 等大规模场景的成本超线性（每环境步 ∝ N^1.64）；本轮论文复现固定 2v2，
     不混入 scaling 预算。
4. **不移植的内容**：SEU-SRTP 的 gymnasium 接口、自建 MAPPO/PPO、N-v-N 配置生成器、
   HumanAgent、Tacview 渲染。它们与 HARL 的 runner/buffer 接口不兼容，且不属于论文
   复现范围。保留为后续创新方向的可选资产。

---

## 4. 本项目对代码的改动清单（可追溯）

| 文件 | 改动 | 目的 | 是否改变算法语义 |
|---|---|---|---|
| `harl/envs/lag/JSBSim/tasks/multiplecombat_task.py` | 从论文官方仓库复制（仅清理行尾空白） | 恢复 4-agent 自博弈语义 | 是（复现目标语义） |
| `harl/envs/lag/JSBSim/envs/env_base.py` | 核对后未改动（差异仅为空行） | — | 否 |
| `harl/envs/lag/JSBSim/envs/multiplecombat_env.py` | 核对后未改动（差异仅为空行） | — | 否 |
| `harl/runners/off_policy_base_runner.py` | `np.int` → `np.int32`；加入计时打点 | numpy 2 兼容；成本测量 | 否 |
| `harl/runners/on_policy_base_runner.py` / `on_policy_ha_runner.py` | 加入计时打点 | 成本测量 | 否 |
| `harl/runners/off_policy_ha_runner.py` | 加入计时打点 | 成本测量 | 否 |
| `harl/utils/profiler.py`（新增） | 环境变量 `HARL_PROFILE_JSONL` 控制 | 纯 wall-clock 记录 | 否 |
| `harl/utils/envs_tools.py` | 每个 env worker 内 `torch.set_num_threads(1)` | 避免低层策略推理多线程争抢 CPU | 否（仅线程数） |

计时打点默认关闭；未设置 `HARL_PROFILE_JSONL` 时所有调用为 no-op。设置后每次记录
包含 `event / wall_time / elapsed_s` 及事件字段，不参与训练计算。

---

## 5. 已知限制

- 论文官方仓库是 tarball 获取，无 git 历史；其文件与上游 HARL 的对应关系通过逐文件
  diff 建立，无法给出论文仓库的提交 SHA。
- 论文仓库的 `results/` 中，HASAC Shoot HierarchyVsBaseline 有两条配置相同的运行
  （分别启动于 2025-06-15 11:37:59 与 11:38:15），本审计按配置内容取任一份，
  并记录重复运行的存在。
- 本机使用 gym 0.26.2（论文环境未知，README 建议 0.21.0）。LAG 代码只使用
  `gym.spaces`、`gym.Env`、`gym.utils.seeding`，已用五个任务逐一验证构造、reset、
  step、有限性检查；未发现 API 行为差异。该替代在结果文档中列为 `LIMITATION`。
