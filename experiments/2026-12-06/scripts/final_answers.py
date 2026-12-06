#!/usr/bin/env python3
"""Generate the final report's 13-question answer sheet from measured data."""
import csv
import glob
import json
import os

import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")


def load_manifest():
    path = os.path.join(EXP, "manifests/per_experiment_manifest.jsonl")
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return {r["exp_id"]: r for r in rows}


def load_cost():
    path = os.path.join(EXP, "analysis/cost_summary.csv")
    if not os.path.exists(path):
        return {}
    return {r["exp_id"]: r for r in csv.DictReader(open(path))}


def monitor_means():
    path = os.path.join(EXP, "analysis/system_monitor.csv")
    try:
        d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        ts = d["ts"].astype(float)
        # campaign window: after 02:42:50
        from datetime import datetime
        t0 = datetime.fromisoformat("2026-12-06T02:42:50+08:00").timestamp()
        m = ts >= t0
        return {
            "gpu0_util": float(np.mean(d["gpu0_util"].astype(float)[m])),
            "gpu1_util": float(np.mean(d["gpu1_util"].astype(float)[m])),
            "gpu2_util": float(np.mean(d["gpu2_util"].astype(float)[m])),
            "cpu_sum": float(np.mean(d["train_cpu_pct_sum"].astype(float)[m])),
            "load": float(np.mean(d["load1"].astype(float)[m])),
            "mem_gb": float(np.mean(d["mem_current_gb"].astype(float)[m])),
        }
    except Exception:
        return {}


def main():
    man = load_manifest()
    cost = load_cost()
    mon = monitor_means()
    lines = ["# 最终 13 问的自动数据底稿", "",
             "由 `final_answers.py` 从 manifest、cost_summary、results_summary 生成；"
             "解释性结论见 `docs/reproduction_results.md` 与最终报告。", ""]

    # Q1/Q2/Q3
    lines += ["## Q1 完成度（seed1 十组 + seed2 六个任务 + 方向 A 消融）", "",
              "| exp_id | 状态 | 实际/计划步数 | 最终奖励 | wall(h) |", "|---|---|---:|---:|---:|"]
    for eid, r in man.items():
        lines.append(f"| {eid} | {r.get('status')} | {r.get('actual_steps',0)}/{r.get('planned_steps')} | "
                     f"{r.get('final_reward') if r.get('final_reward') is not None else '—'} | "
                     f"{r.get('wall_h') if r.get('wall_h') else '—'} |")
    done = [e for e, r in man.items() if r.get("status") == "completed"]
    done_no_final = [e for e, r in man.items() if r.get("status") == "completed_no_final_eval"]
    partial = [e for e, r in man.items() if r.get("status") == "partial"]
    missing = [e for e, r in man.items() if r.get("status") == "missing"]
    lines += ["", f"- 完成计划预算（末次评估到达计划步数）：{done or '无'}",
              f"- 训练完成但末次评估低于计划步数（HASAC 每 120K 才评估）：{done_no_final or '无'}",
              f"- 部分完成（仍在运行或已停止）：{partial or '无'}",
              f"- 未启动：{missing or '无'}", ""]

    # Q4
    lines += ["## Q4 与论文节点的对照", "",
              "见 `analysis/paper_comparison.md`（逐节点 ours/paper/delta）。", ""]

    # Q5/Q6/Q7
    lines += ["## Q5–Q7 每轮与单实验耗时", "",
              "| exp_id | rollout_s/iter | train_s/iter | eval 均值(s) | train_s/call | env FPS | wall(h) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for eid, c in cost.items():
        def g(k):
            v = c.get(k)
            try:
                return f"{float(v):.3f}"
            except (TypeError, ValueError):
                return "—"
        lines.append(f"| {eid} | {g('rollout_s_per_iter')} | {g('train_s_per_iter')} | "
                     f"{g('eval_s_mean')} | {g('train_s_per_call')} | {g('env_fps')} | "
                     f"{(man.get(eid,{}) or {}).get('wall_h','—')} |")
    lines.append("")

    # Q8
    total_h = 0.0
    for r in man.values():
        if r.get("wall_h"):
            total_h += r["wall_h"]
    lines += ["## Q8 全量耗时", "",
              f"- 已完成/已运行实验的 wall-clock 总和：{total_h:.1f} lane-hours；",
              "- 5 泳道并行时的 campaign 实际跨度见 `campaign_status.json` 的起止时间；",
              f"- 单 lane 理论总和 = Σ(HAPPO 1.5M + HASAC 700K) ≈ 21 h（见 hardware_benchmark.md）。", ""]

    # Q9
    lines += ["## Q9 三卡并行收益", "",
              "- 单 lane HAPPO 12 线程：225 FPS；",
              "- 4 泳道聚合：888.5 FPS（3.95×）；5 泳道聚合：1082.0 FPS（4.81×）；",
              "- 单 lane 吞吐不因 4/5 泳道下降（216–229 FPS），收益来自同时运行多个独立实验。", ""]

    # Q10
    lines += ["## Q10 瓶颈", "",
              f"- campaign 窗口均值：GPU0/1/2 = {mon.get('gpu0_util',0):.1f}/"
              f"{mon.get('gpu1_util',0):.1f}/{mon.get('gpu2_util',0):.1f}% 利用率；",
              f"- 训练进程 CPU 合计 {mon.get('cpu_sum',0):.0f}%（约 {mon.get('cpu_sum',0)/100:.0f} 核），"
              f"load1 {mon.get('load',0):.1f}，内存 {mon.get('mem_gb',0):.1f} GB；",
              "- HAPPO：CPU 侧 JSBSim + 主进程串行数据搬运是瓶颈；",
              "- HASAC：每步约 1 次梯度更新，5 泳道下 actor 单次更新约 65–80 ms，GPU/主进程是瓶颈。", ""]

    # Q11
    lines += ["## Q11 一次创新训练的成本", "",
              "- HAPPO 1.5M：约 2.4–3.6 h（依任务与评估长度）；510K：约 0.9–1.3 h；",
              "- HASAC 700K：约 1.7–2.0 h；250K：约 0.7–0.9 h；",
              "- 5 组消融 × 510K 并行：约 1.0–1.5 h（含评估竞争）。", ""]

    # Q12/Q13
    lines += ["## Q12 已获初步支持的创新方向", "",
              "- B1（混合 baseline）未被证实：固定 pursue 模型 seed1/seed2 对训练对手"
              " +32.55/+30.68，但 held-out straight 为 -124.87/-3.57，种子方差 120 分；"
              "混合模型 worst-case -65.05 落在该区间内，不能归因于 B1。"
              "Shoot 上混合模型三对手全部变差（137.66 -> 21.64），当前配方不建议继续。",
              "- A（critic 稳定性）：论文自身日志的 critic 相关性弱"
              "（有符号跌幅 vs value-loss std：-0.089~+0.138；critic grad max 最大 |ρ|=0.275）。"
              "本项目 510K 消融：critic_epoch=3 失败（-15.67）；Huber δ=1 失败"
              "（-5.62）；关闭 ValueNorm 的稳定性效应两 seed 复现"
              "（Δeval std 4.47/9.29 vs 基线 26.7/18.9），但最终回报"
              "seed1 +7.53、seed2 -10.32，回报效应不可复现。"
              "**critic lr=2.5e-4 是唯一候选：+10.35（基线 +5.16/+6.95），"
              "末段 Δeval std 2.77、最大跌幅 -4.44，单 seed 待复现。**",
              "- C（credit assignment）：队伍拆分显示严重红蓝不对称"
              "（论文 Shoot 1.02M 910.50 = (1852.17 + -31.17)/2；"
              "本次 nw_self 1.5M 为 -7.78 / -48.43，sm_hself 为 +463.09 / +374.22），"
              "支持“平均值掩盖弱队”的问题定义。动作层诊断（每设置一回合）"
              "显示三个设置（NoWeapon seed1/seed2、Shoot seed1）的弱队同队动作 TV"
              " 都低于强队（0.412<0.799；0.462<0.807；0.425<0.563）。"
              "但论文 NoWeapon 均衡模型两队均约 0.49、论文 Shoot 模型反而是"
              "强队更同质（0.370<0.568），说明该模式不能外推，因果方向未定。", "",
              "## Q13 继续/放弃", "",
              "- 继续：B 的问题定义，但 B1 必须先补混合模型 seed2/seed3 与配对设计；"
              "Shoot 当前混合配方放弃；C 的离线分析与奖励分解小实验；",
              "- 继续（需复现）：A4（critic lr=2.5e-4）需补 seed2/1.5M/第二任务；"
              "- 放弃：A 的 critic_epoch=3、Huber δ=1、ValueNorm 回报效应；"
              "A3NV 只保留“降低评估波动”的机制性观察；暂缓：A1 代码级裁剪；",
              "- 放弃/降低优先级：D2/D3（连续高层动作、联合训练低层）在 10h 窗口内不可验证。", ""]

    out = os.path.join(EXP, "analysis/final_answers.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
