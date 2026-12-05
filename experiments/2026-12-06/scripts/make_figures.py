#!/usr/bin/env python3
"""Generate campaign figures from collected data.

Figures:
  1. learning_curves_{happo,hasac}.png  ours vs paper reference
  2. paper_node_comparison.png          grouped bars at Table-1 nodes
  3. cost_breakdown.png                 wall-clock composition
  4. system_resources.png               GPU/CPU during campaign
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
REF = "/root/autodl-tmp/lag-official/results/lag/MultipleCombat-2v2"
OUT = os.path.join(EXP, "analysis/figures")

TASK_SLUG = {
    "NoWeapon/HierarchySelfplay": "nw_hself",
    "NoWeapon/Selfplay": "nw_self",
    "NoWeapon/vsBaseline": "nw_vsbase",
    "ShootMissile/HierarchySelfplay": "sm_hself",
    "ShootMissile/HierarchyVsBaseline": "sm_hvsbase",
}
TASK_LABEL = {
    "nw_hself": "NoWeapon HierarchySelfplay",
    "nw_self": "NoWeapon Selfplay",
    "nw_vsbase": "NoWeapon vsBaseline",
    "sm_hself": "ShootMissile HierarchySelfplay",
    "sm_hvsbase": "ShootMissile HierarchyVsBaseline",
}
NODES = {
    "happo": [510000, 1020000, 1500000],
    "hasac": [130000, 370000, 610000],
}
PAPER = {
    "happo": {
        "nw_hself": [(-54.13, 510000), (-37.56, 1020000), (31.61, 1500000)],
        "nw_self": [(-13.81, 510000), (-41.23, 1020000), (-66.92, 1500000)],
        "nw_vsbase": [(-109.71, 510000), (-95.81, 1020000), (-96.68, 1500000)],
        "sm_hself": [(385.27, 510000), (910.50, 1020000), (782.46, 1500000)],
        "sm_hvsbase": [(13.52, 510000), (25.07, 1020000), (1090.17, 1500000)],
    },
    "hasac": {
        "nw_hself": [(30.14, 130000), (30.25, 370000), (30.20, 610000)],
        "nw_self": [(-24.88, 130000), (-31.12, 370000), (-26.92, 610000)],
        "nw_vsbase": [(31.53, 130000), (30.68, 370000), (29.38, 610000)],
        "sm_hself": [(-6.79, 130000), (735.59, 370000), (918.70, 610000)],
        "sm_hvsbase": [(4.77, 130000), (203.80, 370000), (468.34, 610000)],
    },
}
# note: hasac nw_self 610K paper value is 7.82, fixed below at build time
PAPER["hasac"]["nw_self"] = [(-24.88, 130000), (-31.12, 370000), (7.82, 610000)]


def find_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def read_progress(path):
    xs, ys = [], []
    if not path or not os.path.exists(path):
        return xs, ys
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 2:
            continue
        try:
            xs.append(int(float(p[0])))
            ys.append(float(p[1]))
        except ValueError:
            pass
    return xs, ys


def paper_progress(algo, slug):
    pats = glob.glob(os.path.join(REF, "*", "*", algo, "run_formal", "seed-*", "progress.txt"))
    for p in pats:
        # .../<NoWeapon|ShootMissile>/<Task>/<algo>/run_formal/<seed>/progress.txt
        task = "/".join(p.split("/")[-6:-4])
        if TASK_SLUG.get(task) == slug:
            return read_progress(p)
    return [], []


def fig_learning_curves():
    for algo in ["happo", "hasac"]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=False)
        axes = axes.ravel()
        for i, slug in enumerate(TASK_SLUG.values()):
            ax = axes[i]
            exp_id = f"{algo}_{slug}"
            run = find_run(exp_id)
            xs, ys = read_progress(os.path.join(run, "progress.txt") if run else None)
            px, py = paper_progress(algo, slug)
            if px:
                ax.plot(px, py, "--", color="0.55", lw=1.2, label="paper (reference)")
            if xs:
                ax.plot(xs, ys, "-", color="#1f77b4", lw=1.5, label="ours")
            ax.set_title(TASK_LABEL[slug], fontsize=10)
            ax.set_xlabel("env steps")
            ax.set_ylabel("eval avg episode reward")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[5].axis("off")
        fig.suptitle(f"{algo.upper()}: evaluation reward (ours vs paper artifacts)", fontsize=13)
        fig.tight_layout()
        path = os.path.join(OUT, f"learning_curves_{algo}.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print("saved", path)


def fig_node_comparison():
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    for ax, algo in zip(axes, ["happo", "hasac"]):
        sl = list(TASK_SLUG.values())
        width = 0.13
        for j, node_j in enumerate(NODES[algo]):
            ours, paper = [], []
            for slug in sl:
                run = find_run(f"{algo}_{slug}")
                xs, ys = read_progress(os.path.join(run, "progress.txt") if run else None)
                our_val = None
                if xs:
                    # nearest evaluation within one eval interval
                    tol = 30000 if algo == "happo" else 1
                    cand = [(abs(x - node_j), y) for x, y in zip(xs, ys) if abs(x - node_j) <= tol]
                    if cand:
                        our_val = min(cand)[1]
                ours.append(our_val)
                paper_vals = dict((n, v) for v, n in PAPER[algo][slug])
                paper.append(paper_vals.get(node_j))
            x = np.arange(len(sl))
            off = (j - 1) * width * 2
            ax.bar(x + off - width / 2, [np.nan if v is None else v for v in ours], width,
                   label=f"{node_j//1000}K ours", color="#1f77b4", alpha=0.9 - 0.2 * j)
            ax.bar(x + off + width / 2, [np.nan if v is None else v for v in paper], width,
                   label=f"{node_j//1000}K paper", color="#ff7f0e", alpha=0.9 - 0.2 * j)
        ax.set_xticks(np.arange(len(sl)))
        ax.set_xticklabels([TASK_LABEL[s] for s in sl], rotation=15, fontsize=8)
        ax.set_title(f"{algo.upper()} at paper nodes (ours vs paper Table 1)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    path = os.path.join(OUT, "paper_node_comparison.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def fig_cost_breakdown():
    summary = json.load(open(os.path.join(EXP, "analysis/results_summary.json")))
    happo = [r for r in summary if r["algo"] == "happo" and r.get("rollout_s")]
    hasac = [r for r in summary if r["algo"] == "hasac" and r.get("rollout_s")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, rows, title in [(axes[0], happo, "HAPPO"), (axes[1], hasac, "HASAC")]:
        labels = [r["exp_id"] for r in rows]
        rollout = np.array([r["rollout_s"] for r in rows])
        train = np.array([r["train_s"] + r.get("compute_s", 0) for r in rows])
        ev = np.array([r["eval_s"] for r in rows])
        x = np.arange(len(labels))
        ax.bar(x, rollout / 3600, label="rollout/env", color="#4c78a8")
        ax.bar(x, train / 3600, bottom=rollout / 3600, label="train/compute", color="#f58518")
        ax.bar(x, ev / 3600, bottom=(rollout + train) / 3600, label="eval (logged)", color="#54a24b")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, fontsize=8)
        ax.set_ylabel("hours (profiled segments)")
        ax.set_title(f"{title} wall-clock composition")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT, "cost_breakdown.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def fig_stability():
    """Paper vs ours: critic loss, critic grad norm, evaluation reward."""
    ps_dir = os.path.join(EXP, "analysis/paper_stability")
    os_dir = os.path.join(EXP, "analysis/our_stability")
    slugs = [s for s in TASK_SLUG.values()]
    fig, axes = plt.subplots(3, len(slugs), figsize=(4 * len(slugs), 9), sharex="row")
    for j, slug in enumerate(slugs):
        pp = os.path.join(ps_dir, f"{slug}.npz")
        op = os.path.join(os_dir, f"{slug}_critic.npz")
        oe = os.path.join(os_dir, f"{slug}_eval.npz")
        if not os.path.exists(pp):
            continue
        p = np.load(pp)
        if len(p["value_loss"]):
            axes[0, j].plot(p["value_loss_steps"], p["value_loss"], color="0.6", lw=0.9)
        if len(p["critic_grad"]):
            axes[1, j].plot(p["critic_grad_steps"], p["critic_grad"], color="0.6", lw=0.9)
        axes[2, j].plot(p["eval_steps"], p["eval_rewards"], "--", color="0.6", lw=1.0)
        if os.path.exists(op):
            o = np.load(op)
            if len(o["value_loss"]):
                axes[0, j].plot(o["value_loss_steps"], o["value_loss"], color="#1f77b4", lw=0.9)
            if len(o["critic_grad"]):
                axes[1, j].plot(o["critic_grad_steps"], o["critic_grad"], color="#1f77b4", lw=0.9)
        if os.path.exists(oe):
            oe = np.load(oe)
            axes[2, j].plot(oe["steps"], oe["rewards"], "-", color="#1f77b4", lw=1.2)
        axes[0, j].set_title(TASK_LABEL[slug], fontsize=9)
        axes[2, j].set_xlabel("env steps")
        axes[2, j].ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
        for r in range(3):
            axes[r, j].grid(alpha=0.25)
    axes[0, 0].set_ylabel("critic value loss")
    axes[1, 0].set_ylabel("critic grad norm")
    axes[2, 0].set_ylabel("eval reward")
    fig.suptitle("Critic stability and evaluation: paper (gray dashed) vs ours (blue)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUT, "stability_comparison.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def fig_resources():
    path = os.path.join(EXP, "analysis/system_monitor.csv")
    if not os.path.exists(path):
        print("no system_monitor.csv")
        return
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if data.size == 0:
        return
    ts = data["ts"].astype(float)
    hours = (ts - ts.min()) / 3600
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for i in range(3):
        axes[0].plot(hours, data[f"gpu{i}_util"].astype(float), label=f"GPU{i} util %")
    axes[0].set_ylabel("GPU util %")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(hours, data["train_cpu_pct_sum"].astype(float), color="#f58518")
    axes[1].set_ylabel("sum CPU% of train procs")
    axes[1].grid(alpha=0.3)
    axes[2].plot(hours, data["load1"].astype(float), label="load1")
    axes[2].plot(hours, data["train_rss_gb_sum"].astype(float), label="train RSS GB")
    axes[2].set_ylabel("load / RSS")
    axes[2].set_xlabel("hours since monitor start")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    fig.suptitle("System resources during campaign")
    fig.tight_layout()
    path = os.path.join(OUT, "system_resources.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_learning_curves()
    fig_node_comparison()
    fig_cost_breakdown()
    fig_stability()
    fig_resources()


if __name__ == "__main__":
    main()
