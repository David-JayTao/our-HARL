# our-HARL: HARL × LAG 空战多智能体强化学习复现平台

本仓库以 [PKU-MARL/HARL](https://github.com/PKU-MARL/HARL) 为算法框架，
以 LAG（JSBSim 空战仿真）为环境，复现论文
*Light Aircraft Game: Basic Implementation and training results analysis*
（[arXiv:2506.14164](https://arxiv.org/abs/2506.14164)）中的 HAPPO/HASAC 实验，
并在此基础上开展可验证的算法改进。

- 论文官方代码：[xiaxiaoguang/LightAircraftGame](https://github.com/xiaxiaoguang/LightAircraftGame)
  （HARL 的 LAG 定制 fork；本仓库只移植其 LAG 语义，见 `docs/codebase_audit.md`）
- 原 SRTP 项目：[David-JayTao/SEU-SRTP](https://github.com/David-JayTao/SEU-SRTP)（只读参考）
- 工作分支：`repro/iclr2024-lag-fig10c-20261217`（历史 2025 LAG 复现分支为 `repro/lag-paper-20261206`）

## 最新实验归档（2026-12-17）

- **官方 LAG Table-1**：5 任务 × HAPPO/HASAC 共 10 组 seed=1 全部完成（exit 0），
  含完整 wall time 与 1 GPU/16 核训练成本预测（HAPPO 1.5M 约 2.6–3.9 h/任务；
  HASAC 700K 约 2.0–2.6 h、2M 约 4.7–5.8 h）。
- **ICLR 2024 Figure 10(c)**（`2v2/NoWeapon/vsBaseline`，10M，seed=1）：
  MAPPO 完成（final +31.515，旧 campaign）；HAPPO 完成（final +32.857，新跑）；
  HASAC 到 5,200,000 步 partial（最后真实评估 +34.385@5.2M；旧 campaign HASAC 4.8M partial
  与旧 HAPPO 0.4M partial 保留在 `experiments/iclr2024_lag_fig10c/`）。
- **训练成本探针**：18 个 upstream LAG 任务 × 4 算法 = 72 组，36 成功 / 36 上游不兼容失败；
  覆盖 `lag.yaml` 全部 6 个 canonical 任务选项，输出全任务成本预测 CSV。
- 入口：[`experiments/2026-12-17_lag_all/final_report.md`](experiments/2026-12-17_lag_all/final_report.md)、
  [`cost_report.md`](experiments/2026-12-17_lag_all/cost_report.md)、
  [`failures.md`](experiments/2026-12-17_lag_all/failures.md)、
  [`README.md`](experiments/2026-12-17_lag_all/README.md)（含曲线图与数据集索引）。
- 旧 ICLR 第一阶段归档：[`experiments/iclr2024_lag_fig10c/`](experiments/iclr2024_lag_fig10c/)；
  历史 2025 LAG 论文复现：`experiments/2026-12-06/`（只读保留）。

---

## 1. 环境安装

服务器：Linux + NVIDIA GPU（3 × RTX 4090D），cgroup CPU 配额 48 核。

```bash
# 1) 复用已装好 torch/JSBSim 的环境（或按 HARL README 新建 Python 环境）
conda create -n harl --clone jsbsim
conda activate harl
pip install gym==0.26.2 tensorboardX setproctitle icecream
pip install -e /root/autodl-tmp/our-HARL

# 2) 初始化 JSBSim 气动数据子模块（必须；否则 F16 数据缺失）
git submodule update --init --depth 1 harl/envs/lag/JSBSim/data
```

已验证版本：Python 3.12.3、torch 2.8.0+cu128、JSBSim 1.1.6、
gym 0.26.2、numpy 2.3.2。上游 HARL README 建议 gym 0.21.0；
LAG 只使用 `gym.spaces`/`gym.Env`/`gym.utils.seeding`，五个任务均已验证。

---

## 2. 复现实验

正式实验配置来自论文官方仓库的 `results/**/config.json`，逐份保存在
`experiments/2026-12-06/configs/paper/`，附 SHA256。

```bash
# 单个实验
bash experiments/2026-12-06/scripts/run_one.sh \
  happo_nw_hself experiments/2026-12-06/configs/paper/happo_nw_hself.json \
  0 12 2

# 多泳道调度（读写 configs/campaign_plan.json）
python experiments/2026-12-06/scripts/launch_campaign.py

# 吞吐基准（不产生正式结果）
python experiments/2026-12-06/scripts/bench.py --algo happo --threads 12 --iters 3 --parallel 4
python experiments/2026-12-06/scripts/bench.py --algo hasac --threads 12 --steps 12000 --parallel 4

# 汇总 / 图表 / 归档
python experiments/2026-12-06/scripts/collect_results.py
python experiments/2026-12-06/scripts/make_figures.py
python experiments/2026-12-06/scripts/archive_artifacts.py
```

每个实验目录 `experiments/2026-12-06/runs/<exp_id>/` 包含：

```
launch.log        git SHA、config SHA256、GPU、线程数、起止时间
stdout.log        FPS、异常、评估打印
profile.jsonl     wall-clock 分段（rollout/compute/train/actor/critic/eval）
results/lag/.../  config.json、progress.txt、logs/、models/
```

---

## 3. 目录结构

```
docs/
  paper_reproduction_audit.md   论文范围、Table 1 核对、缺失信息
  codebase_audit.md             HARL / 论文仓库 / SEU-SRTP 差异与继承策略
  reproduction_protocol.md      复现协议（评估口径、预算、偏差、时间纪律）
  hardware_benchmark.md         服务器实测性能与训练成本模型
  reproduction_results.md       HAPPO/HASAC 五任务复现结果与论文对比
  innovation_candidates.md      创新方向、实验设计、初步结果
experiments/2026-12-06/
  configs/paper/                10 组论文官方配置副本
  configs/bench/                基准配置（不作为正式结果）
  manifests/                    实验清单与 campaign 状态
  scripts/                      启动、调度、基准、监控、汇总、绘图、归档
  analysis/                     结果 CSV/JSON/图表、系统监控、论文参考曲线
  artifacts/                    小型归档产物 + SHA256 清单
  runs/                         完整运行目录（不进 Git）
```

---

## 4. 结果索引

- 论文复现对照：`experiments/2026-12-06/analysis/paper_comparison.md`
- 结果汇总：`experiments/2026-12-06/analysis/results_summary.csv`
- 每实验元数据：`experiments/2026-12-06/manifests/per_experiment_manifest.jsonl`
- 图表：
  - `analysis/figures/learning_curves_happo.png` / `learning_curves_hasac.png`
  - `analysis/figures/paper_node_comparison.png`
  - `analysis/figures/cost_breakdown.png`
  - `analysis/figures/stability_comparison.png`
  - `analysis/figures/system_resources.png`
  - `analysis/figures/zeroshot_opponents.png`
  - `analysis/figures/ablation_curves.png`
- 实验记录：`docs/reproduction_results.md`
- 硬件与成本：`docs/hardware_benchmark.md`
- 创新探索：`docs/innovation_candidates.md`
- 失败与修复：`docs/failures.md`
- checkpoint 保真度清单：`analysis/paper_ckpt_validation/MANIFEST.json`

**关键结果（seed1 十组完成；seed2 六个任务）**
- 环境/评估保真：6 条论文 checkpoint 复算与 `progress.txt` 最大差 1.25e-11。
- 评估口径：自博弈表值 =(红队+蓝队)/2；vsBaseline = 红队；评估无回合随机性。
- HAPPO 1.5M：nw_hself -16.24、nw_self -28.11、nw_vsbase +32.55、
  sm_hself +418.65、sm_hvsbase +1540.35；论文同点
  31.61 / -66.92 / -96.68 / 782.46 / 1090.17。
- 方向 A：510K 消融中 critic_epoch=3（-15.67）与 Huber δ=1（-5.62）
  均失败；关闭 ValueNorm 的稳定性效应两 seed 复现（Δeval std 4.47/9.29
  vs 基线 26.7/18.9），但最终回报 seed1 +7.53、seed2 -10.32，回报效应
  不可复现；**critic lr=2.5e-4 是唯一候选**：+10.35（基线 +5.16/+6.95），
  末段 Δeval std 2.77、最大跌幅 -4.44，单 seed 待复现。
- 方向 B：固定 pursue 模型在两个 seed 上对训练对手都强（+32.55/+30.68），
  但 held-out straight 的劣化从 -124.87 到 -3.57，种子方差极大；混合模型
  （单 seed）+7.53 / -65.05 的改善落在该方差内，**B1 未被证实**。
- 方向 C：NoWeapon seed1/seed2 与 Shoot seed1 的动作层诊断均显示
  **弱队同队动作分布更同质**（弱队 TV 0.412/0.462/0.425，对应强队
  0.799/0.807/0.563）；但论文 checkpoint 出现反例（均衡模型两队均约 0.49；
  极端不对称模型强队 0.370 < 弱队 0.568），故只作为诊断线索、不作因果
  结论，见 `docs/innovation_candidates.md` §C.3。
- HASAC NoWeapon 的 seed2 提醒：NoWeapon Selfplay 610K 为 +0.20（论文
  7.82），seed1/seed2 差 7.9 分；“高度复现”是 seed1 的结论。

**注意**：论文 Table 1 的数值是论文报告值，不是本仓库的训练结果；
本项目的结果必须由 `experiments/` 下的运行目录与 `progress.txt` 支撑。
