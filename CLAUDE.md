# our-HARL 项目工作规范

本项目以 **官方 HARL** 为算法框架、**LAG（JSBSim 空战）** 为环境，复现论文
*Light Aircraft Game: Basic Implementation and training results analysis*
（arXiv:2506.14164）中的 HAPPO/HASAC 五任务 2v2 实验，并在此平台上做可验证的
算法改进。

本文件对本仓库内的 Claude Code 会话具有强制约束力。

---

## 一、仓库关系与只读边界

| 仓库 | 角色 | 规则 |
|---|---|---|
| `PKU-MARL/HARL` | 算法上游（`upstream` remote） | 不直接改写其公开语义；必要改动必须单独提交并说明 |
| `xiaxiaoguang/LightAircraftGame` | 论文官方 LAG 实现与实验产物 | 只作为对照来源，不直接作为工作树 |
| `David-JayTao/SEU-SRTP` | 原 SRTP 项目，历史经验来源 | **只读**，禁止修改代码与实验结果 |
| `David-JayTao/our-HARL` | 本项目（`origin`） | 所有新工作在此提交 |

工作分支：`repro/lag-paper-20261206`。不得 force push，不得覆盖远程历史。

---

## 二、实验纪律

1. **配置可追溯**：正式实验必须通过 `--load_config` 加载
   `experiments/<日期>/configs/paper/*.json`，并记录 config SHA256、git SHA、seed。
2. **不得偷改预算**：不得为“对齐论文节点”修改 `episode_length`、
   `n_rollout_threads`、评估回合数、奖励或更新顺序。预算截断必须显式记录。
3. **Baseline 与创新分离**：论文复现实验与创新实验使用不同 exp_id 前缀与目录；
   不得把创新结果写进论文对照表。
4. **单种子不等于显著性**：单 seed 只描述趋势；不得声称统计显著。
5. **证据分级**：报告中的结论必须标注
   `FACT`（直接观察）/ `OBSERVATION`（趋势）/ `HYPOTHESIS`（可能原因）/
   `LIMITATION`（当前无法得出）。
6. **训练成本用实测**：禁止用日志 FPS 反推训练时间；必须使用
   `profile.jsonl` 的 wall-clock 分段或外部计时。
7. **评估口径固定**：HAPPO eval 每 30K 步、20 回合、10 线程；HASAC 每 120K 步、
   40 回合、20 线程；动作确定性。与论文官方 `config.json` 一致。

---

## 三、资源使用

- 服务器：3 × RTX 4090D（24GB），cgroup CPU 配额 48 核，RAM 约 240GB，
  工作盘 `/root/autodl-tmp`（勿写满根分区）。
- LAG 的瓶颈是 **CPU 侧 JSBSim**，GPU 利用率通常 <10%；调度目标是
  **aggregate env-steps/s**，不是单卡利用率。
- 并发泳道默认：每 lane 12 个 rollout worker，`torch_threads=2`；
  4–5 lanes 需先通过 `bench.py` 验证，不得凭感觉开启。
- 每个 env worker 内 `torch.set_num_threads(1)`（已固化）。
- 不得修改系统全局环境；Python 依赖在 `harl` conda 环境内处理。

---

## 四、Git 规范

**Commit message 一律中文**，标题行 `类型：简短动作`，类型：
`基建 / 功能 / 修复 / 优化 / 实验 / 文档 / 杂项`。
正文说明为什么、验证方式、已知限制；保留英文文件名、参数名、实验 ID。
Harness 要求的 `Co-Authored-By:` trailer 保留英文。

禁止提交：API Key、SSH 私钥、`.env`、凭据、缓存、临时文件、巨型原始数据。
大文件（checkpoint、逐 episode 日志）留在服务器，在归档清单中记录路径与 SHA256；
Git 只收配置、关键指标、曲线、实验清单与报告。

---

## 五、归档规范

- 每次 campaign 结束生成 `experiments/<日期>/artifacts/ARCHIVE_MANIFEST.csv`，
  逐文件记录 `experiment, artifact_type, original_path, archive_path, bytes,
  sha256_16, status`。
- 必须归档：`progress.txt`、`config.json`、`summary.json`、`profile.jsonl`、
  `launch.log`、stdout 尾部。
- checkpoint 默认 `kept_on_server`，不复制进 Git；如需归档，先检查体积。
- 只用 `cp` 复制，禁止 `mv`/`rm` 破坏服务器原件。

---

## 六、失败记录

训练失败、崩溃、错误判断必须写入 `docs/reproduction_results.md` 或独立 failure
文档，格式：现象 / 原因 / 代码位置 / 修复 / 验证 / 分类。不要悄悄改掉历史判断；
若纠正了先前判断，写明「原判断是什么、错在哪、如何更正」。
