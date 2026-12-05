#!/usr/bin/env python3
"""Extract HAPPO stability diagnostics from the paper authors' TensorBoard logs.

The paper claims (Sec. 5.4) that HAPPO's critic loss is rugged and that
instability coincides with evaluation-reward drops. This script quantifies
that claim from their own artifacts, not from our runs.
"""
import glob
import json
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REF = "/root/autodl-tmp/lag-official/results/lag/MultipleCombat-2v2"
OUT = "/root/autodl-tmp/our-HARL/experiments/2026-12-06/analysis/paper_stability"

SLUG = {
    "NoWeapon/HierarchySelfplay": "nw_hself",
    "NoWeapon/Selfplay": "nw_self",
    "NoWeapon/vsBaseline": "nw_vsbase",
    "ShootMissile/HierarchySelfplay": "sm_hself",
    "ShootMissile/HierarchyVsBaseline": "sm_hvsbase",
}


def load_scalar(path):
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    out = {}
    for tag in tags:
        events = ea.Scalars(tag)
        out[tag] = (np.array([e.step for e in events], dtype=np.int64),
                    np.array([e.value for e in events], dtype=np.float64))
    return out


def read_run(run_dir):
    # per-scalar subdirectories created by the authors' logger; merge all
    # event files under a group because each scalar lives in its own subdir
    def group(rel):
        paths = glob.glob(os.path.join(run_dir, "logs", rel, "**", "events*"), recursive=True)
        if not paths:
            return None
        merged = {}
        for p in paths:
            try:
                merged.update(load_scalar(p))
            except Exception:
                pass
        return merged

    res = {}
    res["eval"] = group("eval_average_episode_rewards")
    res["critic"] = group("critic")
    res["agent0"] = group("agent_0")
    return res


def get(res, group, tag):
    d = res.get(group)
    if not d or tag not in d:
        return None
    return d[tag]


def stats(x):
    if x is None or len(x) == 0:
        return {}
    x = np.asarray(x, dtype=float)
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "median": float(np.median(x)),
        "max": float(np.max(x)),
        "p95": float(np.percentile(x, 95)),
    }


def spike_ratio(x):
    """max |first difference| / median |value|; a ruggedness proxy."""
    if x is None or len(x) < 3:
        return None
    med = np.median(np.abs(x)) + 1e-12
    return float(np.max(np.abs(np.diff(x))) / med)


def spearman(a, b):
    """Spearman rank correlation without scipy."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 4:
        return None
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt(np.sum(ra ** 2) * np.sum(rb ** 2))
    return float(np.sum(ra * rb) / denom) if denom > 0 else None


def window_stat(series, centers, width, reducer):
    """Reduce a (steps, values) series inside (center-width, center] windows."""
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
    for task, slug in SLUG.items():
        runs = glob.glob(os.path.join(REF, task, "happo", "run_formal", "seed-*"))
        if not runs:
            continue
        run = sorted(runs)[0]
        res = read_run(run)
        ev = get(res, "eval", "eval_average_episode_rewards")
        vl = get(res, "critic", "critic/value_loss")
        cg = get(res, "critic", "critic/critic_grad_norm")
        al = get(res, "agent0", "agent_0/policy_loss")
        ag = get(res, "agent0", "agent_0/actor_grad_norm")
        ent = get(res, "agent0", "agent_0/dist_entropy")

        row = {"task": task, "slug": slug, "run_dir": os.path.relpath(run, "/root/autodl-tmp/lag-official")}
        for name, series in [("value_loss", vl), ("critic_grad_norm", cg),
                             ("policy_loss", al), ("actor_grad_norm", ag),
                             ("dist_entropy", ent)]:
            s = stats(series[1] if series else None)
            for k, v in s.items():
                row[f"{name}_{k}"] = v
        row["value_loss_spike_ratio"] = spike_ratio(vl[1] if vl else None)
        row["critic_grad_spike_ratio"] = spike_ratio(cg[1] if cg else None)
        if ev is not None:
            rews = ev[1]
            drops = np.diff(rews)
            row["eval_n"] = int(len(rews))
            row["eval_min"] = float(np.min(rews))
            row["eval_max"] = float(np.max(rews))
            row["eval_largest_drop"] = float(np.min(drops)) if len(drops) else None
            row["eval_largest_drop_frac"] = (
                float(np.min(drops) / (np.max(rews) - np.min(rews) + 1e-12)) if len(drops) else None
            )
            # Does critic volatility in the preceding 30K-step window co-move
            # with the magnitude of the evaluation drop at this node?
            centers = ev[0][1:]
            drop_mag = -np.diff(rews)  # positive = reward fell
            vl_std = window_stat(vl, centers, 30000, np.std)
            cg_max = window_stat(cg, centers, 30000, np.max)
            ag_std = window_stat(ag, centers, 30000, np.std)
            row["corr_drop_vl_std"] = spearman(drop_mag, vl_std)
            row["corr_drop_critic_grad_max"] = spearman(drop_mag, cg_max)
            row["corr_absdrop_vl_std"] = spearman(np.abs(np.diff(rews)), vl_std)
            row["corr_absdrop_actor_grad_std"] = spearman(np.abs(np.diff(rews)), ag_std)
        rows.append(row)
        # dump aligned series for plotting
        np.savez(
            os.path.join(OUT, f"{slug}.npz"),
            eval_steps=ev[0] if ev is not None else np.array([]),
            eval_rewards=ev[1] if ev is not None else np.array([]),
            value_loss_steps=vl[0] if vl is not None else np.array([]),
            value_loss=vl[1] if vl is not None else np.array([]),
            critic_grad_steps=cg[0] if cg is not None else np.array([]),
            critic_grad=cg[1] if cg is not None else np.array([]),
            actor_grad_steps=ag[0] if ag is not None else np.array([]),
            actor_grad=ag[1] if ag is not None else np.array([]),
            entropy_steps=ent[0] if ent is not None else np.array([]),
            entropy=ent[1] if ent is not None else np.array([]),
        )

    json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=2, ensure_ascii=False)
    cols = ["slug", "value_loss_mean", "value_loss_std", "value_loss_max", "value_loss_spike_ratio",
            "critic_grad_norm_mean", "critic_grad_norm_max", "critic_grad_spike_ratio",
            "eval_min", "eval_max", "eval_largest_drop"]
    lines = ["# 论文 HAPPO 训练稳定性（从作者 TensorBoard 提取）", "",
             "这些是论文官方仓库的日志，不是本项目的训练结果。", "",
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
