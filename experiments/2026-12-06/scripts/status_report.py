#!/usr/bin/env python3
"""Compact campaign status: progress, FPS, ETA for each experiment."""
import glob
import json
import os
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")


def latest_run(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def last_line(path):
    try:
        lines = [l for l in open(path) if l.strip()]
        return lines[-1].strip() if lines else None
    except OSError:
        return None


def profile_stats(path, algo):
    recs = []
    try:
        for line in open(path):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except OSError:
        return None
    if algo == "happo":
        its = [r for r in recs if r.get("event") == "ppo_iteration"]
        if not its:
            return None
        return {"steps": its[-1]["total_num_steps"],
                "rollout_s": sum(r["rollout_s"] for r in its),
                "train_s": sum(r["train_s"] + r["compute_s"] for r in its),
                "eval_s": sum(r["eval_s"] for r in its)}
    ints = [r for r in recs if r.get("event") == "op_interval"]
    if not ints:
        warm = [r for r in recs if r.get("event") == "op_warmup"]
        return {"steps": 0, "rollout_s": 0, "train_s": 0, "eval_s": 0,
                "warmup": warm[0]["seconds"] if warm else None}
    return {"steps": ints[-1]["env_steps"],
            "rollout_s": sum(r["env_s"] for r in ints),
            "train_s": sum(r["train_s"] for r in ints),
            "eval_s": sum(r["eval_s"] for r in ints),
            "intervals": len(ints)}


def main():
    status = {}
    try:
        status = json.load(open(os.path.join(EXP, "manifests/campaign_status.json")))
    except OSError:
        pass
    print(f"{'exp_id':22s} {'state':8s} {'step':>9s} {'reward':>10s} {'FPS':>7s} {'elapsed':>8s}")
    for run in sorted(status.get("lanes", {}).values(), key=lambda x: x.get("gpu", 0)):
        for item in run.get("finished", []):
            eid = item["exp_id"]
            rd = latest_run(eid)
            pl = last_line(os.path.join(rd, "progress.txt")) if rd else None
            parts = pl.split(",") if pl else []
            print(f"{eid:22s} {'done':8s} {parts[0] if parts else '-':>9s} "
                  f"{float(parts[1]) if len(parts) > 1 else float('nan'):>10.2f}")
        eid = run.get("running")
        if not eid:
            continue
        rd = latest_run(eid)
        if not rd:
            print(f"{eid:22s} {'start':8s} {'-':>9s} {'-':>10s} {'-':>7s}")
            continue
        pl = last_line(os.path.join(rd, "progress.txt"))
        parts = pl.split(",") if pl else []
        step = int(float(parts[0])) if parts else 0
        rew = float(parts[1]) if len(parts) > 1 else float("nan")
        algo = "happo" if eid.startswith("happo") else "hasac"
        st = profile_stats(os.path.join(EXP, "runs", eid, "profile.jsonl"), algo)
        fps = "-"
        if st and st["rollout_s"] > 0 and st["steps"] > 0:
            fps = f"{st['steps']/st['rollout_s']:.1f}"
        launch = os.path.join(EXP, "runs", eid, "launch.log")
        elapsed = "-"
        try:
            for line in open(launch):
                if line.startswith("start="):
                    ts = line.strip().split("=", 1)[1]
                    from datetime import datetime
                    t0 = datetime.fromisoformat(ts).timestamp()
                    elapsed = f"{(time.time()-t0)/3600:.1f}h"
        except OSError:
            pass
        print(f"{eid:22s} {'run':8s} {step:9d} {rew:10.2f} {fps:>7s} {elapsed:>8s}")


if __name__ == "__main__":
    main()
