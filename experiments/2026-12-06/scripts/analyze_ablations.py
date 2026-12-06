#!/usr/bin/env python3
"""Compare direction-A critic-stability ablations with the seed1 baseline.

Each arm is a 510K HAPPO NoWeapon Selfplay run (same task/config except the
intervention). Metrics are computed from the on-disk progress.txt (eval curve)
and TensorBoard scalars (critic value_loss / critic_grad_norm).

Outputs:
  analysis/ablation_summary.csv
  analysis/ablation_summary.json
"""
import csv
import glob
import json
import os

import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
OUT = os.path.join(EXP, "analysis")
BUDGET = 510_000

ARMS = [
    ("baseline_seed1", "happo_nw_self", "无干预（论文配置，seed1）"),
    ("baseline_seed2", "happo_nw_self_s2", "无干预（论文配置，seed2）"),
    ("a2_critic_epoch3", "a2_critic_epoch3", "critic_epoch 5→3"),
    ("a3_no_valuenorm", "a3_no_valuenorm", "关闭 ValueNorm"),
    ("a3_no_valuenorm_s2", "a3_no_valuenorm_s2", "关闭 ValueNorm（seed2 复现）"),
    ("a3_huber_delta1", "a3_huber_delta1", "Huber delta 10→1"),
    ("a4_critic_lr2.5e-4", "a4_critic_lr2.5e-4", "critic_lr 5e-4→2.5e-4"),
]


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def read_progress(run_dir):
    path = os.path.join(run_dir, "progress.txt")
    steps, vals = [], []
    if not os.path.exists(path):
        return np.array(steps), np.array(vals)
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            try:
                steps.append(int(float(parts[0])))
                vals.append(float(parts[1]))
            except ValueError:
                continue
    return np.array(steps), np.array(vals)


def load_scalar(run_dir, tag):
    """Merge tensorboard event files; return (steps, values) for a scalar tag."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    steps, vals = [], []
    patterns = [
        os.path.join(run_dir, "logs", tag.replace("/", os.sep), "**", "events.out.tfevents.*"),
        os.path.join(run_dir, "logs", "**", "events.out.tfevents.*"),
    ]
    seen = set()
    for pat in patterns:
        for f in glob.glob(pat, recursive=True):
            if f in seen:
                continue
            seen.add(f)
            try:
                ea = EventAccumulator(f, size_guidance={"scalars": 0})
                ea.Reload()
                if tag not in ea.Tags().get("scalars", []):
                    continue
                ev = ea.Scalars(tag)
                steps.extend(e.step for e in ev)
                vals.extend(e.value for e in ev)
            except Exception:
                continue
    order = np.argsort(steps)
    steps = np.asarray(steps, dtype=np.int64)[order]
    vals = np.asarray(vals, dtype=np.float64)[order]
    if len(steps):
        # de-duplicate identical steps (event files can overlap)
        uniq, idx = np.unique(steps, return_index=True)
        vals = vals[idx]
        steps = uniq
    return steps, vals


def metric_stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    d = np.abs(np.diff(x)) if len(x) > 1 else np.array([0.0])
    med = float(np.median(np.abs(x)))
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "max_abs": float(np.max(np.abs(x))),
        "spike_ratio": float(np.max(d) / (med + 1e-12)) if len(d) else None,
    }


def main():
    rows = []
    for label, exp_id, note in ARMS:
        run = latest_run(exp_id)
        if not run:
            continue
        steps, evals = read_progress(run)
        if len(steps) == 0:
            continue
        mask = steps <= BUDGET
        steps, evals = steps[mask], evals[mask]
        final_step = int(steps[-1]) if len(steps) else 0
        final_eval = float(evals[-1]) if len(evals) else None

        # last-40% window, comparable across arms with different reached steps
        lo = max(0, int(0.6 * len(evals)))
        win = evals[lo:]
        d = np.diff(win) if len(win) > 1 else np.array([0.0])

        crit_steps, vloss = load_scalar(run, "critic/value_loss")
        _, cgrad = load_scalar(run, "critic/critic_grad_norm")
        # both series are per-iteration; align on the first 510K budget
        vloss = vloss[crit_steps <= BUDGET]
        cgrad = cgrad[crit_steps <= BUDGET]

        rows.append({
            "arm": label,
            "exp_id": exp_id,
            "intervention": note,
            "run_dir": run,
            "final_step": final_step,
            "final_eval": round(final_eval, 4) if final_eval is not None else None,
            "eval_window_mean": round(float(np.mean(win)), 4),
            "eval_window_std": round(float(np.std(win)), 4),
            "eval_last40_delta_std": round(float(np.std(d)), 4),
            "eval_last40_max_drop": round(float(np.min(d)), 4),
            "critic_value_loss_std": metric_stats(vloss).get("std"),
            "critic_value_loss_spike": metric_stats(vloss).get("spike_ratio"),
            "critic_grad_std": metric_stats(cgrad).get("std"),
            "critic_grad_p95": float(np.percentile(cgrad, 95)) if len(cgrad) else None,
            "critic_grad_spike": metric_stats(cgrad).get("spike_ratio"),
        })

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "ablation_summary.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(OUT, "ablation_summary.json"), "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    # Markdown table for direct inclusion in the report.
    md = ["# Direction-A 510K ablations (NoWeapon Selfplay, HAPPO, seed1)", "",
          "| arm | intervention | reached step | final eval | last-40% eval std | "
          "last-40% max drop | critic grad p95 | critic grad spike |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        def fmt(v, nd=2):
            return "—" if v is None else f"{v:.{nd}f}"
        md.append(f"| {r['arm']} | {r['intervention']} | {r['final_step']} | "
                  f"{fmt(r['final_eval'])} | {fmt(r['eval_last40_delta_std'])} | "
                  f"{fmt(r['eval_last40_max_drop'])} | {fmt(r['critic_grad_p95'], 3)} | "
                  f"{fmt(r['critic_grad_spike'], 1)} |")
    with open(os.path.join(OUT, "ablation_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    for r in rows:
        print(f"{r['arm']:22s} step={r['final_step']:>7d} eval={r['final_eval']} "
              f"win_std={r['eval_window_std']} grad_p95={r['critic_grad_p95']}")


if __name__ == "__main__":
    main()
