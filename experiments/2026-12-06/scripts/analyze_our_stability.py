#!/usr/bin/env python3
"""Stability and coordination diagnostics for OUR campaign runs.

Reads HARL TensorBoard logs from each exp_id's latest run:
- critic/value_loss, critic/critic_grad_norm
- agent{i}/policy_loss, agent{i}/actor_grad_norm, agent{i}/dist_entropy
- eval_average_episode_rewards
Computes ruggedness, eval-drop correlations, and within-team entropy spread.
"""
import glob
import json
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
OUT = os.path.join(EXP, "analysis/our_stability")

HAPPO_RUNS = {
    "happo_nw_hself": "nw_hself",
    "happo_nw_self": "nw_self",
    "happo_nw_vsbase": "nw_vsbase",
    "happo_sm_hself": "sm_hself",
    "happo_sm_hvsbase": "sm_hvsbase",
}


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def load_events(run_dir):
    files = glob.glob(os.path.join(run_dir, "logs", "**", "events.out.tfevents.*"), recursive=True)
    merged = {}
    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ea.Tags().get("scalars", []):
                events = ea.Scalars(tag)
                merged[tag] = (np.array([e.step for e in events], dtype=np.int64),
                               np.array([e.value for e in events], dtype=np.float64))
        except Exception:
            pass
    return merged


def stats(x):
    if x is None or len(x) == 0:
        return {}
    x = np.asarray(x, dtype=float)
    return {"n": int(len(x)), "mean": float(np.mean(x)), "std": float(np.std(x)),
            "max": float(np.max(x)), "p95": float(np.percentile(x, 95))}


def spike_ratio(x):
    if x is None or len(x) < 3:
        return None
    return float(np.max(np.abs(np.diff(x))) / (np.median(np.abs(x)) + 1e-12))


def spearman(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 4:
        return None
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else None


def window_stat(series, centers, width, reducer):
    if series is None:
        return None
    steps, vals = series
    out = []
    for c in centers:
        mask = (steps > c - width) & (steps <= c)
        out.append(reducer(vals[mask]) if mask.any() else np.nan)
    return np.array(out, dtype=float)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for exp_id, slug in HAPPO_RUNS.items():
        run = latest_run(exp_id)
        if not run:
            continue
        ev = load_events(run)
        vl = ev.get("critic/value_loss")
        cg = ev.get("critic/critic_grad_norm")
        eval_s = ev.get("eval_average_episode_rewards")
        row = {"exp_id": exp_id, "slug": slug, "run_dir": os.path.relpath(run, ROOT)}
        for name, s in [("value_loss", vl), ("critic_grad_norm", cg)]:
            for k, v in stats(s[1] if s else None).items():
                row[f"{name}_{k}"] = v
        row["value_loss_spike_ratio"] = spike_ratio(vl[1] if vl else None)
        row["critic_grad_spike_ratio"] = spike_ratio(cg[1] if cg else None)
        np.savez(
            os.path.join(OUT, f"{slug}_critic.npz"),
            value_loss_steps=vl[0] if vl else np.array([]),
            value_loss=vl[1] if vl else np.array([]),
            critic_grad_steps=cg[0] if cg else np.array([]),
            critic_grad=cg[1] if cg else np.array([]),
        )

        # per-agent entropy spread (coordination proxy)
        entropies = {}
        for tag, s in ev.items():
            if tag.endswith("/dist_entropy"):
                entropies[tag.split("/")[0]] = s
        ent_keys = sorted(entropies, key=lambda k: int(k.replace("agent", "")))
        if len(ent_keys) >= 2:
            # align by step via interpolation on the shortest grid
            base_tag = ent_keys[0]
            steps = entropies[base_tag][0]
            arrs = []
            for t in ent_keys:
                s, v = entropies[t]
                arrs.append(np.interp(steps, s, v))
            arrs = np.array(arrs)
            row["entropy_agents"] = ",".join(ent_keys)
            row["entropy_time_std_mean"] = float(np.mean(np.std(arrs, axis=0)))
            if len(arrs) >= 4:  # selfplay: agents 0,1 red; 2,3 blue
                row["entropy_within_team0_std"] = float(np.mean(np.std(arrs[[0, 1]], axis=0)))
                row["entropy_within_team1_std"] = float(np.mean(np.std(arrs[[2, 3]], axis=0)))
            np.savez(os.path.join(OUT, f"{slug}_entropy.npz"), steps=steps, values=arrs,
                     names=np.array(ent_keys))

        if eval_s is not None and len(eval_s[1]) > 4:
            rews = eval_s[1]
            row["eval_n"] = int(len(rews)); row["eval_min"] = float(rews.min()); row["eval_max"] = float(rews.max())
            row["eval_largest_drop"] = float(np.min(np.diff(rews)))
            centers = eval_s[0][1:]
            drop_mag = -np.diff(rews)
            vl_std = window_stat(vl, centers, 30000, np.std)
            cg_max = window_stat(cg, centers, 30000, np.max)
            row["corr_drop_vl_std"] = spearman(drop_mag, vl_std)
            row["corr_drop_critic_grad_max"] = spearman(drop_mag, cg_max)
            np.savez(os.path.join(OUT, f"{slug}_eval.npz"),
                     steps=eval_s[0], rewards=rews)
        rows.append(row)

    json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=2, ensure_ascii=False)
    cols = ["exp_id", "value_loss_mean", "value_loss_std", "value_loss_max", "value_loss_spike_ratio",
            "critic_grad_norm_mean", "critic_grad_norm_max", "critic_grad_spike_ratio",
            "entropy_within_team0_std", "entropy_within_team1_std",
            "eval_n", "eval_min", "eval_max", "eval_largest_drop",
            "corr_drop_vl_std", "corr_drop_critic_grad_max"]
    lines = ["# 本项目 HAPPO 运行稳定性（进行中）", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            vals.append(f"{v:.3g}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
