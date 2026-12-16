#!/usr/bin/env python3
"""Export real evaluation data and generate all figures for ICLR 2024 Fig. 10(c).

Data sources (never fabricated, never interpolated/extrapolated beyond observed points):
- logs/<algo>/lag/MultipleCombat-2v2/NoWeapon/vsBaseline/<algo>/<algo>_seed1/seed-*/progress.txt
  (evaluation episode return at each eval point; HASAC also episode length)
- logs/<algo>/profile.jsonl (wall-clock timing per iteration / op_interval when profiler enabled)
- logs/<algo>/lag/.../seed-*/config.json (effective config saved by HARL)
- logs/<algo>/launch.log, logs/<algo>/exit_code, logs/throughput_<algo>.csv

Step convention:
- MAPPO/HAPPO progress step = training env steps (20 threads x episode_length 1000).
- HASAC progress step (harness cur_step) = warmup_steps (10,000) + training env steps.
  For the x axis and cross-algorithm comparison we use training env steps =
  harness_step - 10,000, and keep harness_step in the CSV. Raw progress.txt files are
  never modified.

Smoothing (same method and window for all algorithms):
- Gaussian kernel smoother evaluated only at observed eval points in env-step space:
  w_ij = exp(-0.5 * ((x_j - x_i) / sigma)^2), sigma = 500,000 env steps.
  No resampling, no padding, no extrapolation. Curves end at the actual last eval point.
"""
import csv
import glob
import json
import os
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/iclr2024_lag_fig10c")
DATA = os.path.join(EXP, "data")
FIG = os.path.join(EXP, "figures")
ALGOS = ["mappo", "happo", "hasac"]
COLORS = {"mappo": "#2ca02c", "happo": "#1f77b4", "hasac": "#9467bd"}
LABELS = {"mappo": "MAPPO", "happo": "HAPPO", "hasac": "HASAC"}
TARGET_STEPS = 10_000_000
SEED = 1
HASAC_WARMUP = 10_000
SMOOTH_SIGMA = 500_000
CAMPAIGN_START = datetime(2026, 12, 17, 3, 31, 34).timestamp()  # CST wall time
STOP_DEADLINE = CAMPAIGN_START + 19.5 * 3600
HARD_DEADLINE = CAMPAIGN_START + 20 * 3600


def latest_run(algo):
    pat = os.path.join(EXP, "logs", algo, "lag", "MultipleCombat-2v2", "NoWeapon",
                       "vsBaseline", algo, f"{algo}_seed1", "seed-*")
    runs = sorted(glob.glob(pat), key=os.path.getmtime)
    return runs[-1] if runs else None


def sha16(path):
    import hashlib
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    return h


def read_progress(run):
    rows = []
    p = os.path.join(run, "progress.txt") if run else None
    if not p or not os.path.exists(p):
        return rows
    seen = {}
    for line in open(p, encoding="utf-8"):
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            hs = int(float(parts[0]))
            rew = float(parts[1])
            ln = float(parts[2]) if len(parts) > 2 else None
        except ValueError:
            continue
        seen[hs] = (hs, rew, ln)
    for hs in sorted(seen):
        rows.append({"harness_step": hs, "eval_return": seen[hs][1],
                     "eval_length": seen[hs][2]})
    return rows


def read_profile(algo):
    p = os.path.join(EXP, "logs", algo, "profile.jsonl")
    evs = []
    if not os.path.exists(p):
        return evs
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            e = r.get("event")
            if e in ("ppo_iteration", "op_interval"):
                evs.append(r)
    return evs


def profile_step(algo, r):
    if algo == "hasac":
        return r.get("env_steps")
    return r.get("total_num_steps")


def collect(algo):
    run = latest_run(algo)
    prog = read_progress(run)
    prof = read_profile(algo)
    # map aligned training step -> profile record (closest exact match)
    prof_by_step = {}
    for r in prof:
        s = profile_step(algo, r)
        if s is not None:
            if algo == "hasac":
                s_aligned = int(s) - HASAC_WARMUP
            else:
                s_aligned = int(s)
            prof_by_step[s_aligned] = r
    rows = []
    for r in prog:
        hs = r["harness_step"]
        aligned = hs - HASAC_WARMUP if algo == "hasac" else hs
        pr = prof_by_step.get(aligned)
        if pr is None:
            # tolerate any difference in recorded step conventions: nearest profile step
            if prof_by_step:
                cand = min(prof_by_step, key=lambda x: abs(x - aligned))
                pr = prof_by_step[cand]
        rows.append({
            "algo": algo,
            "seed": SEED,
            "step": aligned,
            "harness_step": hs,
            "eval_return": r["eval_return"],
            "eval_length": "" if r["eval_length"] is None else r["eval_length"],
            "wall_time_s": (pr.get("elapsed_s", "") if pr else ""),
            "recorded_env_steps": (profile_step(algo, pr) if pr else ""),
        })
    # actual training progress from profile even if after last eval
    actual_steps = 0
    total_env_interactions = 0
    wall_time_s = 0.0
    if prof:
        last = prof[-1]
        ps = profile_step(algo, last)
        if ps is not None:
            total_env_interactions = int(ps)
            actual_steps = int(ps) - (HASAC_WARMUP if algo == "hasac" else 0)
        wall_time_s = float(last.get("elapsed_s", 0.0))
    if rows:
        actual_steps = max(actual_steps, max(r["step"] for r in rows))
    return {
        "algo": algo,
        "run": run,
        "rows": rows,
        "profile": prof,
        "actual_steps": actual_steps,
        "total_env_interactions": total_env_interactions if total_env_interactions else actual_steps,
        "wall_time_s": wall_time_s,
        "config_path": os.path.join(run, "config.json") if run else None,
    }


def smooth_gaussian(x, y, sigma=SMOOTH_SIGMA):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.zeros_like(y)
    for i in range(len(x)):
        w = np.exp(-0.5 * ((x - x[i]) / sigma) ** 2)
        out[i] = np.sum(w * y) / np.sum(w)
    return out


def auc_common(raw_curves, common_start, common_end, n=20001):
    grid = np.linspace(common_start, common_end, n)
    vals = {}
    for a, rows in raw_curves.items():
        if not rows:
            continue
        xs = np.array([r["step"] for r in rows], dtype=float)
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        # linear interpolation between observed eval points inside the common range
        vals[a] = float(np.trapz(np.interp(grid, xs, ys), grid))
    return vals


def common_interval(curves):
    starts, ends = [], []
    for a in ALGOS:
        rows = curves[a]["rows"]
        if rows:
            starts.append(rows[0]["step"])
            ends.append(rows[-1]["step"])
    if not ends:
        return 0, 0
    return max(starts), min(ends)


def grid_metrics(rows, start, end, grid_step=1_000_000):
    if not rows:
        return None, None
    xs = np.array([r["step"] for r in rows], dtype=float)
    ys = np.array([r["eval_return"] for r in rows], dtype=float)
    last = end
    grid = np.arange(grid_step, last + 1e-9, grid_step)
    if len(grid) == 0:
        gx = xs[(xs >= start) & (xs <= end)]
        gy = np.interp(gx, xs, ys)
        if len(gy) < 2:
            return None, None
        return float(np.mean(np.abs(np.diff(gy)))), float(np.std(gy))
    gy = np.interp(grid, xs, ys)
    return float(np.mean(np.abs(np.diff(gy)))), float(np.std(gy))


def setup_plot():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    png = os.path.join(FIG, name + ".png")
    pdf = os.path.join(FIG, name + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    setup_plot()
    curves = {a: collect(a) for a in ALGOS}

    # ---- write per-algo CSVs (raw real eval points) ----
    for a in ALGOS:
        rows = curves[a]["rows"]
        p = os.path.join(DATA, f"{a}_seed1.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["algo", "seed", "step", "harness_step", "eval_return",
                        "eval_length", "wall_time_s", "recorded_env_steps",
                        "smooth_sigma_steps", "eval_return_smooth"])
            xs = [r["step"] for r in rows]
            ys = [r["eval_return"] for r in rows]
            sm = smooth_gaussian(xs, ys) if rows else []
            for i, r in enumerate(rows):
                w.writerow([r["algo"], r["seed"], r["step"], r["harness_step"],
                            f"{r['eval_return']:.10g}", r["eval_length"],
                            r["wall_time_s"], r["recorded_env_steps"],
                            SMOOTH_SIGMA, f"{sm[i]:.10g}"])
    # ---- summary.csv ----
    c_start, c_end = common_interval(curves)
    aucs = auc_common({a: curves[a]["rows"] for a in ALGOS}, c_start, c_end) if c_end > c_start else {}
    # learning-speed threshold: 50% of best final tail3 mean across algos
    tail_means = {}
    for a in ALGOS:
        ys = [r["eval_return"] for r in curves[a]["rows"]]
        tail_means[a] = float(np.mean(ys[-3:])) if ys else float("nan")
    valid_tail = [v for v in tail_means.values() if not np.isnan(v)]
    best_tail = max(valid_tail) if valid_tail else float("nan")
    thresh50 = 0.5 * best_tail if not np.isnan(best_tail) else float("nan")

    summary_rows = []
    for a in ALGOS:
        c = curves[a]
        rows = c["rows"]
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        xs = np.array([r["step"] for r in rows], dtype=float)
        sm = smooth_gaussian(xs, ys) if len(ys) else np.array([])
        status = "not_started"
        actual = c["actual_steps"]
        if rows:
            # completed if reached target within one protocol step and process finished
            exit_path = os.path.join(EXP, "logs", a, "exit_code")
            exited = os.path.exists(exit_path)
            if actual >= TARGET_STEPS:
                status = "completed_10M" if exited else "running_reached_10M"
            else:
                status = f"partial_{actual}"
        tail3_mean = tail_means[a] if rows else float("nan")
        tail3_std = float(np.std(ys[-3:])) if len(ys) >= 1 else float("nan")
        aux_abs, aux_std = grid_metrics(rows, max(c_start, 1_000_000), c_end) if c_end > 0 else (None, None)
        steps50 = ""
        if len(sm):
            idx = np.where(sm >= thresh50)[0]
            if len(idx):
                steps50 = int(xs[idx[0]])
        wall_h = c["wall_time_s"] / 3600.0 if c["wall_time_s"] else 0.0
        avg_fps = actual / c["wall_time_s"] if c["wall_time_s"] and actual else float("nan")
        latest_ck = ""
        lt = os.path.join(EXP, "checkpoints", a, "latest.txt")
        if os.path.exists(lt):
            latest_ck = open(lt).read().strip()
        summary_rows.append({
            "algo": a, "seed": SEED, "target_steps": TARGET_STEPS,
            "actual_training_env_steps": actual,
            "total_env_interactions": c["total_env_interactions"],
            "first_eval_step": int(xs[0]) if len(xs) else "",
            "last_eval_step": int(xs[-1]) if len(xs) else "",
            "eval_count": len(rows),
            "final_eval_return": f"{ys[-1]:.6f}" if len(ys) else "",
            "tail3_mean": f"{tail3_mean:.6f}" if len(ys) else "",
            "tail3_std": f"{tail3_std:.6f}" if len(ys) else "",
            "auc_common": f"{aucs[a]:.6f}" if a in aucs else "",
            "auc_common_start": c_start, "auc_common_end": c_end,
            "grid1M_mean_abs_diff": "" if aux_abs is None else f"{aux_abs:.6f}",
            "grid1M_std": "" if aux_std is None else f"{aux_std:.6f}",
            "steps_to_50pct_best_tail": steps50,
            "wall_time_hours": f"{wall_h:.4f}",
            "avg_env_steps_per_s": "" if np.isnan(avg_fps) else f"{avg_fps:.2f}",
            "status": status,
            "config_sha16": sha16(c["config_path"]),
            "latest_checkpoint": latest_ck,
            "run_dir": c["run"] or "",
        })
    sp = os.path.join(DATA, "summary.csv")
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    # ---- Figure 01/02 main reproduction (smoothed curves, no shading) ----
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for a in ALGOS:
        rows = curves[a]["rows"]
        if not rows:
            continue
        xs = np.array([r["step"] for r in rows], dtype=float) / 1e6
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        sm = smooth_gaussian(xs * 1e6, ys)
        ax.plot(xs, sm, color=COLORS[a], lw=2.2, label=LABELS[a])
        ax.plot(xs, ys, color=COLORS[a], lw=0.6, alpha=0.25)
        ax.scatter(xs, ys, color=COLORS[a], s=10, alpha=0.45, zorder=3)
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("ICLR 2024 Figure 10(c) Reproduction — LAG Non-weapon (2 agents)")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlim(left=0)
    ax.legend(loc="best", frameon=False)
    ax.text(0.99, 0.02, "seed=1 (single seed; no cross-seed shading)\n"
            f"Gaussian smoothing sigma={SMOOTH_SIGMA/1e6:.2f}M steps",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#444444")
    save_fig(fig, "01_fig10c_reproduction")
    # 02 is PDF of the same main figure
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for a in ALGOS:
        rows = curves[a]["rows"]
        if not rows:
            continue
        xs = np.array([r["step"] for r in rows], dtype=float) / 1e6
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        sm = smooth_gaussian(xs * 1e6, ys)
        ax.plot(xs, sm, color=COLORS[a], lw=2.2, label=LABELS[a])
        ax.plot(xs, ys, color=COLORS[a], lw=0.6, alpha=0.25)
        ax.scatter(xs, ys, color=COLORS[a], s=10, alpha=0.45, zorder=3)
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("ICLR 2024 Figure 10(c) Reproduction — LAG Non-weapon (2 agents)")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlim(left=0)
    ax.legend(loc="best", frameon=False)
    ax.text(0.99, 0.02, "seed=1 (single seed; no cross-seed shading)\n"
            f"Gaussian smoothing sigma={SMOOTH_SIGMA/1e6:.2f}M steps",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#444444")
    pdf_path = os.path.join(FIG, "02_fig10c_reproduction.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 03 raw curves ----
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for a in ALGOS:
        rows = curves[a]["rows"]
        if not rows:
            continue
        xs = np.array([r["step"] for r in rows], dtype=float) / 1e6
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        ax.plot(xs, ys, color=COLORS[a], lw=1.2, marker="o", ms=3.2,
                alpha=0.85, label=LABELS[a])
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("Raw Evaluation Returns (no smoothing, no shading)")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlim(left=0)
    ax.legend(loc="best", frameon=False)
    ax.text(0.99, 0.02, "seed=1", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9, color="#444444")
    save_fig(fig, "03_fig10c_raw_curves")

    # ---- Figure 04 smoothed curves ----
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for a in ALGOS:
        rows = curves[a]["rows"]
        if not rows:
            continue
        xs = np.array([r["step"] for r in rows], dtype=float)
        ys = np.array([r["eval_return"] for r in rows], dtype=float)
        sm = smooth_gaussian(xs, ys)
        ax.plot(xs / 1e6, sm, color=COLORS[a], lw=2.2, label=LABELS[a])
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("Smoothed Evaluation Returns")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlim(left=0)
    ax.legend(loc="best", frameon=False)
    ax.text(0.99, 0.02, "seed=1; Gaussian kernel sigma=0.5M steps\n"
            "evaluated at observed eval points only",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#444444")
    save_fig(fig, "04_fig10c_smoothed_curves")

    # ---- Figure 05 training progress (wall-clock) ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for a in ALGOS:
        prof = curves[a]["profile"]
        if not prof:
            continue
        ts, ss = [], []
        for r in prof:
            ps = profile_step(a, r)
            if ps is None:
                continue
            aligned = int(ps) - (HASAC_WARMUP if a == "hasac" else 0)
            ts.append((r["wall_time"] - CAMPAIGN_START) / 3600.0)
            ss.append(aligned / 1e6)
        ax.plot(ts, ss, color=COLORS[a], lw=1.8, label=LABELS[a])
        if ts:
            ax.scatter([ts[-1]], [ss[-1]], color=COLORS[a], s=22, zorder=4)
            ax.annotate(f"{LABELS[a]}: {ss[-1]:.2f}M", (ts[-1], ss[-1]),
                        textcoords="offset points", xytext=(4, 4),
                        fontsize=8, color=COLORS[a])
    ax.axhline(TARGET_STEPS / 1e6, color="black", ls="--", lw=1, alpha=0.6,
               label="Target 10M env steps")
    ax.axvline((STOP_DEADLINE - CAMPAIGN_START) / 3600.0, color="red", ls=":",
               lw=1, alpha=0.7, label="Planned stop (19.5h)")
    ax.axvline((HARD_DEADLINE - CAMPAIGN_START) / 3600.0, color="darkred", ls=":",
               lw=1, alpha=0.7, label="Hard deadline (20h)")
    ax.set_xlabel("Wall-clock hours since campaign START (2026-12-17 03:31:34 CST)")
    ax.set_ylabel("Training Environment Steps (M)")
    ax.set_title("Training Progress (actual wall time)")
    ax.legend(loc="best", frameon=False, fontsize=8)
    save_fig(fig, "05_training_progress")

    # ---- Figure 06 throughput ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for a in ALGOS:
        prof = curves[a]["profile"]
        if len(prof) < 2:
            continue
        ts, rates = [], []
        prev_t, prev_s = None, None
        for r in prof:
            ps = profile_step(a, r)
            if ps is None:
                continue
            aligned = int(ps) - (HASAC_WARMUP if a == "hasac" else 0)
            t = r["wall_time"]
            if prev_t is not None and t > prev_t:
                dt = t - prev_t
                ds = aligned - prev_s
                if dt > 0 and ds > 0:
                    ts.append((t - CAMPAIGN_START) / 3600.0)
                    rates.append(ds / dt)
            prev_t, prev_s = t, aligned
        if ts:
            ax.plot(ts, rates, color=COLORS[a], lw=1.0, alpha=0.75,
                    label=f"{LABELS[a]} (mean {np.mean(rates):.0f} steps/s)")
    ax.set_xlabel("Wall-clock hours since campaign START")
    ax.set_ylabel("Training throughput (env steps / s)")
    ax.set_title("Measured Training Throughput (wall-clock intervals)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="best", frameon=False, fontsize=8)
    save_fig(fig, "06_training_throughput")

    # ---- Figure 07 final return comparison ----
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    present = [a for a in ALGOS if curves[a]["rows"]]
    x = np.arange(len(present))
    width = 0.36
    finals = [curves[a]["rows"][-1]["eval_return"] for a in present]
    tails = [tail_means[a] for a in present]
    bars1 = ax.bar(x - width / 2, finals, width, color=[COLORS[a] for a in present],
                   label="Final eval return")
    bars2 = ax.bar(x + width / 2, tails, width,
                   color=[COLORS[a] for a in present], alpha=0.55, hatch="//",
                   edgecolor="black", linewidth=0.5, label="Tail-3 eval mean")
    for b, v in zip(list(bars1) + list(bars2), finals + tails):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3 if v >= 0 else -10),
                    ha="center", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{LABELS[a]}\n(steps={curves[a]['rows'][-1]['step']/1e6:.2f}M)"
                        for a in present], fontsize=9)
    ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("Final Policy Performance (seed=1)")
    ax.legend(loc="best", frameon=False, fontsize=8)
    save_fig(fig, "07_final_return_comparison")

    # ---- Figure 08 equal-steps comparison over common covered range ----
    if present and c_end > c_start:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
        ax = axes[0]
        for a in present:
            rows = [r for r in curves[a]["rows"] if r["step"] <= c_end]
            xs = np.array([r["step"] for r in rows], dtype=float)
            ys = np.array([r["eval_return"] for r in rows], dtype=float)
            sm = smooth_gaussian(xs, ys)
            ax.plot(xs / 1e6, sm, color=COLORS[a], lw=2.0, label=LABELS[a])
        ax.set_xlabel("Environment Steps (M)")
        ax.set_ylabel("Evaluation Episode Return")
        ax.set_title(f"Equal-step comparison (0–{c_end/1e6:.2f}M covered range)")
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax2 = axes[1]
        auc_vals = [aucs.get(a, np.nan) for a in present]
        ax2.bar(range(len(present)), auc_vals,
                color=[COLORS[a] for a in present], alpha=0.85)
        for i, v in enumerate(auc_vals):
            if not np.isnan(v):
                ax2.annotate(f"{v:.1f}", (i, v), textcoords="offset points",
                             xytext=(0, 3 if v >= 0 else -10), ha="center", fontsize=8)
        ax2.set_xticks(range(len(present)))
        ax2.set_xticklabels([LABELS[a] for a in present], fontsize=9)
        ax2.set_ylabel("AUC over common interval (return × steps)")
        ax2.set_title(f"AUC [{c_start/1e6:.2f}M, {c_end/1e6:.2f}M]")
        ax2.axhline(0, color="black", lw=0.8)
        fig.tight_layout()
        save_fig(fig, "08_equal_steps_comparison")

    print("Wrote data and figures.")
    for r in summary_rows:
        print(r["algo"], r["status"], "steps", r["actual_training_env_steps"],
              "last_eval", r["final_eval_return"], "wall_h", r["wall_time_hours"],
              "avg_fps", r["avg_env_steps_per_s"])


if __name__ == "__main__":
    main()
