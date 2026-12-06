#!/usr/bin/env python3
"""Collect campaign results into CSV/Markdown comparison tables.

Reads each exp_id's latest run directory under runs/<exp_id>/results/,
parses progress.txt and profile.jsonl, and compares against the paper's
Table 1 reference values (hard-coded here from the audit, with provenance).

FACT-only: values are read from files; no interpolation is performed.
"""
import csv
import glob
import json
import os
import re

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")

PAPER = {
    "happo_nw_hself": {"510000": -54.13, "1020000": -37.56, "1500000": 31.61},
    "happo_nw_self": {"510000": -13.81, "1020000": -41.23, "1500000": -66.92},
    "happo_nw_vsbase": {"510000": -109.71, "1020000": -95.81, "1500000": -96.68},
    "happo_sm_hself": {"510000": 385.27, "1020000": 910.50, "1500000": 782.46},
    "happo_sm_hvsbase": {"510000": 13.52, "1020000": 25.07, "1500000": 1090.17},
    "hasac_nw_hself": {"130000": 30.14, "370000": 30.25, "610000": 30.20},
    "hasac_nw_self": {"130000": -24.88, "370000": -31.12, "610000": 7.82},
    "hasac_nw_vsbase": {"130000": 31.53, "370000": 30.68, "610000": 29.38},
    "hasac_sm_hself": {"130000": -6.79, "370000": 735.59, "610000": 918.70},
    "hasac_sm_hvsbase": {"130000": 4.77, "370000": 203.80, "610000": 468.34},
}


def latest_run_dir(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    if not pats:
        return None
    return max(pats, key=os.path.getmtime)


def parse_progress(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    for line in open(path):
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 2:
            continue
        try:
            rows.append({"step": int(float(parts[0])), "reward": float(parts[1]),
                         "len": float(parts[2]) if len(parts) > 2 else None})
        except ValueError:
            pass
    return rows


def parse_profile(path):
    recs = []
    if not path or not os.path.exists(path):
        return recs
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return recs


def nearest(rows, target, tol):
    best = None
    for r in rows:
        d = abs(r["step"] - target)
        if d <= tol and (best is None or d < abs(best["step"] - target)):
            best = r
    return best


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+",
                    default=[os.path.join(EXP, "manifests/experiments.csv")])
    args = ap.parse_args()
    manifest = {}
    for mpath in args.manifests:
        with open(mpath) as f:
            for r in csv.DictReader(f):
                manifest[r["exp_id"]] = r

    out = []
    for exp_id, meta in manifest.items():
        run_dir = latest_run_dir(exp_id)
        rec = {
            "exp_id": exp_id,
            "algo": meta["algo"],
            "task": meta["task"],
            "seed": meta["seed"],
            "planned_steps": int(meta["budget_steps"]),
            "run_dir": os.path.relpath(run_dir, ROOT) if run_dir else "",
            "status": "missing",
        }
        if not run_dir:
            out.append(rec)
            continue
        progress = parse_progress(os.path.join(run_dir, "progress.txt"))
        rec["evals"] = len(progress)
        rec["last_step"] = progress[-1]["step"] if progress else 0
        rec["last_reward"] = progress[-1]["reward"] if progress else None
        rec["peak_reward"] = max((r["reward"] for r in progress), default=None)
        # HASAC evaluates only up to 610K but trains to 700K; use the process
        # exit code as the completion criterion, not the last eval step.
        exit_file = os.path.join(EXP, "runs", exp_id, "exit_code")
        training_completed = False
        try:
            training_completed = "RC=0" in open(exit_file).read()
        except OSError:
            pass
        rec["training_completed"] = training_completed
        if progress and progress[-1]["step"] >= rec["planned_steps"]:
            rec["status"] = "finished"
        elif training_completed:
            rec["status"] = "finished_no_final_eval"
        else:
            rec["status"] = "partial"

        prof = parse_profile(os.path.join(EXP, "runs", exp_id, "profile.jsonl"))
        if meta["algo"] == "happo":
            its = [r for r in prof if r.get("event") == "ppo_iteration"]
            if its:
                rec["rollout_s"] = sum(r["rollout_s"] for r in its)
                rec["train_s"] = sum(r["train_s"] for r in its)
                rec["compute_s"] = sum(r["compute_s"] for r in its)
                rec["eval_s"] = sum(r["eval_s"] for r in its)
                rec["env_fps_rollout"] = its[-1]["total_num_steps"] / rec["rollout_s"] if rec["rollout_s"] else None
                rec["iters"] = len(its)
        else:
            ints = [r for r in prof if r.get("event") == "op_interval"]
            if ints:
                rec["rollout_s"] = sum(r["env_s"] for r in ints)
                rec["train_s"] = sum(r["train_s"] for r in ints)
                rec["eval_s"] = sum(r["eval_s"] for r in ints)
                env_steps = ints[-1]["env_steps"] - (ints[0]["env_steps"] - 0)
                rec["env_fps_rollout"] = env_steps / rec["rollout_s"] if rec["rollout_s"] else None
                rec["train_calls"] = sum(r["train_calls"] for r in ints)

        # paper node values (nearest exact; tolerance one eval interval).
        # Innovation/ablation exp_ids have no Table-1 reference; keep their
        # measured rows but no paper comparison.
        paper_base = exp_id if exp_id in PAPER else re.sub(r"_s\d+$", "", exp_id)
        if paper_base not in PAPER:
            out.append(rec)
            continue
        tol = 30000 if meta["algo"] == "happo" else 0
        paper_rows = []
        for k, v in PAPER[paper_base].items():
            node = int(k)
            r = nearest(progress, node, tol if tol else 1)
            paper_rows.append({
                "node": node,
                "ours": r["reward"] if r else None,
                "our_step": r["step"] if r else None,
                "paper": v,
                "delta": (r["reward"] - v) if r else None,
            })
        rec["paper_nodes"] = paper_rows
        out.append(rec)

    os.makedirs(os.path.join(EXP, "analysis"), exist_ok=True)
    with open(os.path.join(EXP, "analysis/results_summary.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # CSV summary
    fields = ["exp_id", "algo", "task", "seed", "planned_steps", "last_step", "status",
              "evals", "last_reward", "peak_reward", "env_fps_rollout", "rollout_s",
              "train_s", "compute_s", "eval_s", "train_calls", "run_dir"]
    with open(os.path.join(EXP, "analysis/results_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow(r)

    # Markdown comparison
    lines = ["# 论文节点对照（自动生成）", "",
             "数值来自各实验最近一次运行目录的 `progress.txt`；`ours` 为实际评估值，",
             "`paper` 为论文 Table 1 参考值，`delta = ours - paper`。", ""]
    for r in out:
        # Innovation/ablation arms have no Table-1 reference; they are reported
        # in analysis/ablation_summary.* instead of this paper comparison.
        if not r.get("paper_nodes"):
            continue
        lines.append(f"## {r['exp_id']}  ({r['status']}, {r.get('last_step', 0)}/{r['planned_steps']} steps)")
        lines += ["", "| node | our step | ours | paper | delta |", "|---:|---:|---:|---:|---:|"]
        for n in r["paper_nodes"]:
            def fmt(x):
                return "—" if x is None else f"{x:.2f}"
            lines.append(f"| {n['node']} | {n['our_step'] or '—'} | {fmt(n['ours'])} | {fmt(n['paper'])} | {fmt(n['delta'])} |")
        lines.append("")
    with open(os.path.join(EXP, "analysis/paper_comparison.md"), "w") as f:
        f.write("\n".join(lines))

    print("wrote analysis/results_summary.{json,csv} and paper_comparison.md")
    for r in out:
        print(r["exp_id"], r["status"], f"{r.get('last_step', 0)}/{r['planned_steps']}",
              "peak=", None if r.get("peak_reward") is None else round(r["peak_reward"], 2))


if __name__ == "__main__":
    main()
