#!/usr/bin/env python3
"""Build the measured wall-clock cost table from profile.jsonl files."""
import csv
import glob
import json
import os

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def read_profile(exp_id):
    recs = []
    path = os.path.join(EXP, "runs", exp_id, "profile.jsonl")
    if not os.path.exists(path):
        return recs
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return recs


def wall_hours(exp_id):
    path = os.path.join(EXP, "runs", exp_id, "launch.log")
    start = end = None
    try:
        for line in open(path):
            if line.startswith("start="):
                from datetime import datetime
                start = datetime.fromisoformat(line.split("=", 1)[1].strip()).timestamp()
            if line.startswith("end="):
                from datetime import datetime
                v = line.split("=", 1)[1].strip().split()[0]
                end = datetime.fromisoformat(v).timestamp()
    except OSError:
        pass
    return (end - start) / 3600 if start and end else None


def main():
    manifest = [r["exp_id"] for r in csv.DictReader(open(os.path.join(EXP, "manifests/experiments.csv")))]
    rows = []
    for exp_id in manifest:
        recs = read_profile(exp_id)
        if not recs:
            continue
        row = {"exp_id": exp_id, "wall_h": wall_hours(exp_id)}
        if exp_id.startswith("happo"):
            its = [r for r in recs if r.get("event") == "ppo_iteration"]
            acts = [r for r in recs if r.get("event") == "ppo_actor_update"]
            crits = [r for r in recs if r.get("event") == "ppo_critic_update"]
            advs = [r for r in recs if r.get("event") == "ppo_advantages"]
            evals = [r for r in its if r.get("eval_s", 0) > 0]
            if not its:
                continue
            n = len(its)
            row.update({
                "iters": n,
                "env_steps": its[-1]["total_num_steps"],
                "rollout_s_total": sum(r["rollout_s"] for r in its),
                "compute_s_total": sum(r["compute_s"] for r in its),
                "train_s_total": sum(r["train_s"] for r in its),
                "eval_s_total": sum(r["eval_s"] for r in its),
                "save_s_total": sum(r["save_s"] for r in its),
                "rollout_s_per_iter": sum(r["rollout_s"] for r in its) / n,
                "train_s_per_iter": sum(r["train_s"] for r in its) / n,
                "actor_update_s_mean": sum(r["seconds"] for r in acts) / len(acts) if acts else None,
                "actor_updates": len(acts),
                "critic_update_s_mean": sum(r["seconds"] for r in crits) / len(crits) if crits else None,
                "advantages_s_mean": sum(r["seconds"] for r in advs) / len(advs) if advs else None,
                "n_evals": len(evals),
                "eval_s_mean": sum(r["eval_s"] for r in evals) / len(evals) if evals else None,
                "rollout_fps": its[-1]["total_num_steps"] / sum(r["rollout_s"] for r in its),
            })
        else:
            ints = [r for r in recs if r.get("event") == "op_interval"]
            warm = [r for r in recs if r.get("event") == "op_warmup"]
            if not ints:
                continue
            evals = [r for r in ints if r.get("eval_s", 0) > 0]
            calls = sum(r["train_calls"] for r in ints)
            env_s = sum(r["env_s"] for r in ints)
            row.update({
                "intervals": len(ints),
                "warmup_s": warm[0]["seconds"] if warm else None,
                "env_steps": ints[-1]["env_steps"],
                "action_s_total": sum(r["action_s"] for r in ints),
                "env_s_total": env_s,
                "insert_s_total": sum(r["insert_s"] for r in ints),
                "train_s_total": sum(r["train_s"] for r in ints),
                "critic_s_total": sum(r["critic_s"] for r in ints),
                "actor_s_total": sum(r["actor_s"] for r in ints),
                "train_calls": calls,
                "eval_s_total": sum(r["eval_s"] for r in ints),
                "n_evals": len(evals),
                "eval_s_mean": sum(r["eval_s"] for r in evals) / len(evals) if evals else None,
                "train_s_per_call": sum(r["train_s"] for r in ints) / calls if calls else None,
                "env_fps": calls * 12 / env_s if env_s else None,
            })
        rows.append(row)

    os.makedirs(os.path.join(EXP, "analysis"), exist_ok=True)
    out = os.path.join(EXP, "analysis/cost_summary.csv")
    fields = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, "rows", len(rows))
    for r in rows:
        if r["exp_id"].startswith("happo"):
            print(r["exp_id"], "iters", r.get("iters"), "rollout/iter %.3fs" % (r.get("rollout_s_per_iter") or 0),
                  "train/iter %.3fs" % (r.get("train_s_per_iter") or 0),
                  "eval mean", None if r.get("eval_s_mean") is None else round(r["eval_s_mean"], 1))
        else:
            print(r["exp_id"], "train/call %.4fs" % (r.get("train_s_per_call") or 0),
                  "env fps %.1f" % (r.get("env_fps") or 0),
                  "eval mean", None if r.get("eval_s_mean") is None else round(r["eval_s_mean"], 1))


if __name__ == "__main__":
    main()
