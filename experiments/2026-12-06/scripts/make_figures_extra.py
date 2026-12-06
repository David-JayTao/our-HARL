#!/usr/bin/env python3
"""Supplementary figures for the 2026-12-06 report.

1. zeroshot_opponents.png — cross-opponent zero-shot evaluation.
2. ablation_curves.png    — direction-A 510K ablations vs baseline (if data ready).
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
OUT = os.path.join(EXP, "analysis/figures")

# Validated categorical slots 1-3 (light mode) from the dataviz reference palette.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SURFACE = "#ffffff"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def annotate_bars(ax, bars):
    for b in bars:
        h = b.get_height()
        off = 7 if h >= 0 else -18
        ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, off), textcoords="offset points",
                    ha="center", va="bottom" if h >= 0 else "top",
                    fontsize=7.2, color=TEXT)


def zeroshot_figure():
    path = os.path.join(EXP, "analysis/zeroshot_summary.csv")
    rows = [r for r in csv.DictReader(open(path)) if r["checkpoint_step"] == "final"]
    val = {(r["exp_id"], r["opponent"].split("(")[0]): float(r["eval_reward"]) for r in rows}

    panels = [
        ("NoWeapon vsBaseline", ["pursue", "maneuver", "straight"],
         [("happo_nw_vsbase", "fixed pursue, seed1", BLUE),
          ("happo_nw_vsbase_s2", "fixed pursue, seed2", ORANGE),
          ("happo_nw_vsbase_mix", "mixed pool, seed1", AQUA)],
         "pursue = training opponent; straight = held-out"),
        ("ShootMissile HierarchyVsBaseline", ["maneuver", "pursue", "dodge"],
         [("happo_sm_hvsbase", "fixed maneuver, seed1", BLUE),
          ("happo_sm_hvsbase_mix", "mixed pool, seed1", ORANGE)],
         "maneuver = training opponent"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, (title, opponents, models, note) in zip(axes, panels):
        x = np.arange(len(opponents))
        n = len(models)
        w = 0.8 / n
        for i, (exp_id, label, color) in enumerate(models):
            vals = [val.get((exp_id, o), np.nan) for o in opponents]
            bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92,
                          label=label, color=color, edgecolor=SURFACE, linewidth=1.2,
                          zorder=3)
            annotate_bars(ax, bars)
        ax.axhline(0, color=MUTED, linewidth=0.9, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([o.capitalize() for o in opponents])
        ax.set_ylabel("Evaluation average episode reward", fontsize=9, color=MUTED)
        ax.set_title(f"{title}\n({note})", fontsize=10.5, color=TEXT, loc="left")
        style_axes(ax)
        ax.margins(y=0.14)
        ax.legend(frameon=False, fontsize=8.2, loc="best")
    fig.suptitle("Zero-shot opponent shift: performance on training vs unseen scripted opponents",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(OUT, "zeroshot_opponents.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


def ablation_figure():
    path = os.path.join(EXP, "analysis/results_summary.csv")
    if not os.path.exists(path):
        return
    runs = {r["exp_id"]: r["run_dir"] for r in csv.DictReader(open(path))}
    arms = [
        ("happo_nw_self", "baseline (critic_epoch=5)", BLUE),
        ("a2_critic_epoch3", "critic_epoch=3", ORANGE),
        ("a3_no_valuenorm", "no ValueNorm", AQUA),
        ("a3_huber_delta1", "Huber delta=1", "#f2a600"),
        ("a4_critic_lr2.5e-4", "critic lr=2.5e-4", "#6a4ce2"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    plotted = 0
    for exp_id, label, color in arms:
        run_dir = runs.get(exp_id)
        if not run_dir:
            continue
        prog = os.path.join(ROOT, run_dir, "progress.txt")
        if not os.path.exists(prog):
            continue
        steps, vals = [], []
        for line in open(prog):
            p = line.strip().split(",")
            if len(p) >= 2:
                try:
                    steps.append(int(float(p[0]))); vals.append(float(p[1]))
                except ValueError:
                    pass
        if not steps:
            continue
        steps = np.asarray(steps)
        vals = np.asarray(vals)
        mask = steps <= 510000
        if not mask.any():
            continue
        ax.plot(steps[mask] / 1e3, vals[mask], color=color, linewidth=2,
                marker="o", markersize=3.2, label=label)
        plotted += 1
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Environment steps (thousands)", fontsize=9, color=MUTED)
    ax.set_ylabel("Evaluation average episode reward", fontsize=9, color=MUTED)
    ax.set_title("Direction A: critic-stability interventions (NoWeapon Selfplay, HAPPO, 510K)",
                 fontsize=11, color=TEXT, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.2)
    fig.tight_layout()
    out = os.path.join(OUT, "ablation_curves.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


TASK_META = {
    "happo_nw_hself": ("NoWeapon HierarchySelfplay", "happo", "NoWeapon/HierarchySelfplay"),
    "happo_nw_self": ("NoWeapon Selfplay", "happo", "NoWeapon/Selfplay"),
    "happo_nw_vsbase": ("NoWeapon vsBaseline", "happo", "NoWeapon/vsBaseline"),
    "hasac_nw_self": ("HASAC NoWeapon Selfplay", "hasac", "NoWeapon/Selfplay"),
    "hasac_sm_hself": ("HASAC Shoot HierarchySelfplay", "hasac", "ShootMissile/HierarchySelfplay"),
    "hasac_sm_hvsbase": ("HASAC Shoot HierarchyVsBaseline", "hasac", "ShootMissile/HierarchyVsBaseline"),
}
REF = "/root/autodl-tmp/lag-official/results/lag/MultipleCombat-2v2"


def read_progress(path):
    xs, ys = [], []
    if not path or not os.path.exists(path):
        return xs, ys
    for line in open(path):
        p = line.strip().split(",")
        if len(p) >= 2:
            try:
                xs.append(int(float(p[0]))); ys.append(float(p[1]))
            except ValueError:
                pass
    return xs, ys


def find_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def paper_progress(algo, task_path):
    pats = glob.glob(os.path.join(REF, "*", "*", algo, "run_formal", "seed-*", "progress.txt"))
    for p in pats:
        if "/".join(p.split("/")[-6:-4]) == task_path:
            return read_progress(p)
    return [], []


def seed_variance_figure():
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    axes = axes.ravel()
    for ax, (exp_id, (title, algo, task_path)) in zip(axes, TASK_META.items()):
        xs1, ys1 = read_progress(os.path.join(find_run(exp_id) or "", "progress.txt"))
        xs2, ys2 = read_progress(os.path.join(find_run(exp_id + "_s2") or "", "progress.txt"))
        px, py = paper_progress(algo, task_path)
        if px:
            ax.plot(np.asarray(px) / 1e3, py, "--", color="#9c9c9c", lw=1.2, label="paper")
        if xs1:
            ax.plot(np.asarray(xs1) / 1e3, ys1, "-", color=BLUE, lw=1.8, label="ours seed1")
        if xs2:
            ax.plot(np.asarray(xs2) / 1e3, ys2, "-", color=ORANGE, lw=1.8, label="ours seed2")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("env steps (k)", fontsize=8.5, color=MUTED)
        ax.set_ylabel("eval reward", fontsize=8.5, color=MUTED)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Seed variance: same config and budget, different seeds (paper curve as reference)",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(OUT, "seed_variance.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    zeroshot_figure()
    ablation_figure()
    seed_variance_figure()
