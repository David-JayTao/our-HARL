#!/usr/bin/env python3
"""Evaluate trained vsBaseline policies against alternate scripted opponents.

Zero training cost: loads each run's latest checkpoint and runs the standard
evaluation protocol under several fixed baseline types. Results go to
analysis/zeroshot_summary.csv.

Usage:
  python run_zeroshot_evals.py --seed 1
  python run_zeroshot_evals.py --seed 1 --only happo_nw_vsbase
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
EVAL = os.path.join(EXP, "scripts/eval_paper_checkpoint.py")

# exp_id -> list of (label, config path, eval_step)
CASES = {
    "happo_nw_vsbase": [
        ("pursue(train)", f"{EXP}/configs/paper/happo_nw_vsbase.json", 1500000),
        ("maneuver", f"{EXP}/configs/zeroshot/eval_happo_nw_vsbase_vs_maneuver.json", 1500000),
    ],
    "happo_sm_hvsbase": [
        ("maneuver(train)", f"{EXP}/configs/paper/happo_sm_hvsbase.json", 1500000),
        ("pursue", f"{EXP}/configs/zeroshot/eval_happo_sm_hvsbase_vs_pursue.json", 1500000),
        ("dodge", f"{EXP}/configs/zeroshot/eval_happo_sm_hvsbase_vs_dodge.json", 1500000),
    ],
    # Direction B innovation run: trained against a per-episode mixture of
    # pursue/maneuver, evaluated on each fixed opponent.
    "happo_nw_vsbase_mix": [
        ("pursue", f"{EXP}/configs/paper/happo_nw_vsbase.json", 1500000),
        ("maneuver", f"{EXP}/configs/zeroshot/eval_happo_nw_vsbase_vs_maneuver.json", 1500000),
    ],
}


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    if not pats:
        return None
    return max(pats, key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default=None)
    ap.add_argument("--gpu", default="2")
    args = ap.parse_args()

    exp_ids = CASES if args.seed == 1 else {k + f"_s{args.seed}": v for k, v in CASES.items()}
    if args.only:
        exp_ids = {k: v for k, v in exp_ids.items() if k == args.only}

    rows = []
    for exp_id, cases in exp_ids.items():
        run = latest_run(exp_id)
        if not run:
            print("missing run", exp_id)
            continue
        model_dir = os.path.join(run, "models")
        if not os.path.exists(os.path.join(model_dir, "actor_agent0.pt")):
            print("missing model", exp_id)
            continue
        for label, cfg, step in cases:
            tag = f"zs_{exp_id}_{label.split('(')[0]}".replace(" ", "_")
            cmd = [
                sys.executable, EVAL,
                "--algo", "happo",
                "--config", cfg,
                "--checkpoint", model_dir,
                "--gpu", args.gpu,
                "--eval-step", str(step),
                "--exp-name", tag,
            ]
            env = dict(os.environ)
            out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            m = re.search(r"Evaluation average episode reward is ([-\d.eE+]+)", out.stdout + out.stderr)
            val = float(m.group(1)) if m else None
            rows.append({"exp_id": exp_id, "seed": args.seed, "opponent": label,
                         "eval_reward": val, "rc": out.returncode})
            print(exp_id, label, val, "rc", out.returncode, flush=True)

    os.makedirs(os.path.join(EXP, "analysis"), exist_ok=True)
    path = os.path.join(EXP, "analysis/zeroshot_summary.csv")
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "seed", "opponent", "eval_reward", "rc"])
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print("appended", len(rows), "rows to", path)


if __name__ == "__main__":
    main()
