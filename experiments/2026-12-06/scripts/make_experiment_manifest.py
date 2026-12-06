#!/usr/bin/env python3
"""Build a per-experiment manifest with all reproducibility metadata."""
import csv
import glob
import json
import os

import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def read_kv(path):
    out = {}
    try:
        for line in open(path):
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = v
    except OSError:
        pass
    return out


def last_progress(path):
    try:
        lines = [l.strip() for l in open(path) if l.strip()]
    except OSError:
        return None
    if not lines:
        return None
    p = lines[-1].split(",")
    return {"step": int(float(p[0])), "reward": float(p[1]),
            "length": float(p[2]) if len(p) > 2 else None}


def profile(exp_id, algo):
    path = os.path.join(EXP, "runs", exp_id, "profile.jsonl")
    recs = []
    try:
        for line in open(path):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except OSError:
        return {}
    out = {}
    if algo == "happo":
        its = [r for r in recs if r.get("event") == "ppo_iteration"]
        if its:
            out["iters"] = len(its)
            out["rollout_s_total"] = sum(r["rollout_s"] for r in its)
            out["train_s_total"] = sum(r["train_s"] for r in its)
            out["compute_s_total"] = sum(r["compute_s"] for r in its)
            ev = [r for r in its if r.get("eval_s", 0) > 0]
            out["eval_count"] = len(ev)
            out["eval_s_total"] = sum(r["eval_s"] for r in ev)
            out["rollout_s_per_iter"] = out["rollout_s_total"] / len(its)
            out["train_s_per_iter"] = out["train_s_total"] / len(its)
    else:
        ints = [r for r in recs if r.get("event") == "op_interval"]
        warm = [r for r in recs if r.get("event") == "op_warmup"]
        if ints:
            out["intervals"] = len(ints)
            out["warmup_s"] = warm[0]["seconds"] if warm else None
            out["train_calls"] = sum(r["train_calls"] for r in ints)
            out["train_s_total"] = sum(r["train_s"] for r in ints)
            out["env_s_total"] = sum(r["env_s"] for r in ints)
            out["action_s_total"] = sum(r["action_s"] for r in ints)
            out["eval_count"] = sum(1 for r in ints if r.get("eval_s", 0) > 0)
            out["eval_s_total"] = sum(r["eval_s"] for r in ints)
            out["critic_s_total"] = sum(r["critic_s"] for r in ints)
            out["actor_s_total"] = sum(r["actor_s"] for r in ints)
            if out["train_calls"]:
                out["train_s_per_call"] = out["train_s_total"] / out["train_calls"]
    return out


def resource_stats(gpu, start, end):
    path = os.path.join(EXP, "analysis/system_monitor.csv")
    try:
        d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        ts = d["ts"].astype(float)
        m = (ts >= start) & (ts <= end)
        if not m.any():
            return {}
        key = f"gpu{gpu}_util"
        return {
            "gpu_util_mean": float(np.mean(d[key].astype(float)[m])),
            "cpu_pct_sum_mean": float(np.mean(d["train_cpu_pct_sum"].astype(float)[m])),
            "mem_gb_mean": float(np.mean(d["mem_current_gb"].astype(float)[m])),
        }
    except Exception:
        return {}


def main():
    rows = []
    for manifest in ["experiments.csv", "experiments_seed2.csv", "innovation_a.csv"]:
        for r in csv.DictReader(open(os.path.join(EXP, "manifests", manifest))):
            exp_id = r["exp_id"]
            run = latest_run(exp_id)
            launch = read_kv(os.path.join(EXP, "runs", exp_id, "launch.log"))
            row = {
                "exp_id": exp_id, "algo": r["algo"], "task": r["task"], "seed": int(r["seed"]),
                "config": r["config"], "config_sha256": r["config_sha256"],
                "git_sha": launch.get("git_sha"), "gpu": launch.get("gpu"),
                "n_rollout_threads": launch.get("n_rollout_threads"),
                "torch_threads": launch.get("torch_threads"),
                "start": launch.get("start"), "end": launch.get("end"),
                "planned_steps": int(r["budget_steps"]),
                "run_dir": os.path.relpath(run, ROOT) if run else None,
            }
            if not run:
                row["status"] = "missing"
                rows.append(row)
                continue
            prog = last_progress(os.path.join(run, "progress.txt"))
            row["actual_steps"] = prog["step"] if prog else 0
            row["final_reward"] = prog["reward"] if prog else None
            row["final_episode_length"] = prog["length"] if prog else None
            exit_file = os.path.join(EXP, "runs", exp_id, "exit_code")
            training_completed = False
            try:
                training_completed = "RC=0" in open(exit_file).read()
            except OSError:
                pass
            row["training_completed"] = training_completed
            if row["actual_steps"] >= row["planned_steps"]:
                row["status"] = "completed"
            elif training_completed:
                row["status"] = "completed_no_final_eval"
            else:
                row["status"] = "partial"
            row["checkpoint_dir"] = os.path.relpath(os.path.join(run, "models"), ROOT)
            ckpts = sorted(glob.glob(os.path.join(run, "models", "*.pt")))
            row["checkpoint_files"] = ",".join(os.path.basename(p) for p in ckpts)
            row["checkpoint_bytes"] = sum(os.path.getsize(p) for p in ckpts)
            prof = profile(exp_id, r["algo"])
            row.update(prof)
            # wall + resources
            try:
                from datetime import datetime
                if launch.get("start") and launch.get("end"):
                    t0 = datetime.fromisoformat(launch["start"]).timestamp()
                    t1 = datetime.fromisoformat(launch["end"].split()[0]).timestamp()
                    row["wall_h"] = (t1 - t0) / 3600
                    row.update(resource_stats(int(launch.get("gpu", 0)), t0, t1))
            except Exception:
                pass
            rows.append(row)
    out = os.path.join(EXP, "manifests/per_experiment_manifest.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out, "experiments", len(rows))


if __name__ == "__main__":
    main()
