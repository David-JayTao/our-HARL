#!/usr/bin/env python3
"""Recover the two team returns from HAPPO eval average and max.

avg = (red + blue) / 2, max = max(red, blue)  =>  other = 2*avg - max.
This holds for 4-agent selfplay tasks because rewards are team-averaged.
vsBaseline tasks have only red agents (avg == max).
"""
import glob
import json
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
OUT = os.path.join(EXP, "analysis/team_split")

SELFPLAY = {"happo_nw_hself", "happo_nw_self", "happo_sm_hself",
            "happo_nw_hself_s2", "happo_nw_self_s2", "happo_sm_hself_s2"}


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def series(run, tag):
    fs = glob.glob(os.path.join(run, "logs", tag, "**", "events.out.tfevents.*"), recursive=True)
    if not fs:
        return {}
    ea = EventAccumulator(fs[0], size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        return {}
    return {e.step: e.value for e in ea.Scalars(tags[0])}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for exp_id in sorted(SELFPLAY):
        run = latest_run(exp_id)
        if not run:
            continue
        avg = series(run, "eval_average_episode_rewards")
        mx = series(run, "eval_max_episode_rewards")
        for step in sorted(set(avg) & set(mx)):
            a, m = avg[step], mx[step]
            rows.append({"exp_id": exp_id, "step": step, "avg": a, "better_team": m,
                         "other_team": 2 * a - m})
    for exp_id in ["happo_nw_vsbase", "happo_sm_hvsbase",
                   "happo_nw_vsbase_s2", "happo_sm_hvsbase_s2"]:
        run = latest_run(exp_id)
        if not run:
            continue
        avg = series(run, "eval_average_episode_rewards")
        for step in sorted(avg):
            rows.append({"exp_id": exp_id, "step": step, "avg": avg[step],
                         "better_team": avg[step], "other_team": None})

    import csv
    path = os.path.join(OUT, "team_split.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "step", "avg", "better_team", "other_team"])
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(OUT, "team_split.json"), "w"), indent=2)
    print("wrote", path, "rows", len(rows))

    # Paper author's TensorBoard logs: same avg/max decomposition, so the
    # team asymmetry claim has a machine-readable source too.
    paper_root = "/root/autodl-tmp/lag-official/results/lag/MultipleCombat-2v2"
    paper_map = {
        "paper_happo_nw_hself": "NoWeapon/HierarchySelfplay",
        "paper_happo_nw_self": "NoWeapon/Selfplay",
        "paper_happo_sm_hself": "ShootMissile/HierarchySelfplay",
    }
    paper_rows = []
    for exp_id, task in paper_map.items():
        runs = glob.glob(os.path.join(paper_root, task, "happo", "run_formal", "seed-*"))
        if not runs:
            continue
        run = max(runs, key=os.path.getmtime)
        avg = series(run, "eval_average_episode_rewards")
        mx = series(run, "eval_max_episode_rewards")
        for step in sorted(set(avg) & set(mx)):
            a, m = avg[step], mx[step]
            paper_rows.append({"exp_id": exp_id, "step": step, "avg": a,
                               "better_team": m, "other_team": 2 * a - m})
    if paper_rows:
        ppath = os.path.join(OUT, "paper_team_split.csv")
        with open(ppath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["exp_id", "step", "avg", "better_team", "other_team"])
            w.writeheader()
            w.writerows(paper_rows)
        json.dump(paper_rows, open(os.path.join(OUT, "paper_team_split.json"), "w"), indent=2)
        print("wrote", ppath, "rows", len(paper_rows))

    # Gap summary (|better - other|) for every selfplay series.
    for exp_id in sorted({r["exp_id"] for r in rows + paper_rows}):
        rs = [r for r in rows + paper_rows if r["exp_id"] == exp_id and r["other_team"] is not None]
        if not rs:
            continue
        gaps = [abs(r["better_team"] - r["other_team"]) for r in rs]
        print("%-24s n=%d mean_gap=%.1f pct_gt50=%.0f%%"
              % (exp_id, len(gaps), sum(gaps) / len(gaps),
                 100 * sum(g > 50 for g in gaps) / len(gaps)))

    for exp_id in sorted({r["exp_id"] for r in rows}):
        rs = [r for r in rows if r["exp_id"] == exp_id]
        if rs and rs[-1]["other_team"] is not None:
            last = rs[-1]
            print(exp_id, "step", last["step"], "avg %.2f better %.2f other %.2f"
                  % (last["avg"], last["better_team"], last["other_team"]))
        elif rs:
            print(exp_id, "step", rs[-1]["step"], "avg %.2f (vsBaseline)" % rs[-1]["avg"])


if __name__ == "__main__":
    main()
