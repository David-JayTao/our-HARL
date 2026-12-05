#!/usr/bin/env python3
"""Thread-count / concurrency benchmark for HARL on LAG.

Runs short, clearly-labelled benchmark jobs (never used as paper results).
Parses profile.jsonl emitted by harl/utils/profiler.py.

Usage examples:
  python bench.py --algo happo --threads 4 8 12 16 20 --iters 3 --parallel 1
  python bench.py --algo happo --threads 12 --iters 3 --parallel 3
  python bench.py --algo hasac --threads 8 12 16 --steps 4000 --parallel 1
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP_ROOT = os.path.join(ROOT, "experiments/2026-12-06")
RUN_ONE = os.path.join(EXP_ROOT, "scripts/run_one.sh")

PAPER_CFG = {
    "happo": os.path.join(EXP_ROOT, "configs/paper/happo_nw_hself.json"),
    "hasac": os.path.join(EXP_ROOT, "configs/paper/hasac_nw_hself.json"),
}


def make_bench_config(algo, tag, episode_length=100):
    cfg_path = PAPER_CFG[algo]
    cfg = json.load(open(cfg_path))
    cfg["main_args"]["exp_name"] = tag
    # Correct key: the runner reads eval.use_eval. Disable evaluation so the
    # benchmark measures training throughput only.
    cfg["algo_args"]["eval"]["use_eval"] = False
    if algo == "happo":
        cfg["algo_args"]["train"]["episode_length"] = episode_length
        cfg["algo_args"]["train"]["eval_interval"] = 10**9
        cfg["algo_args"]["train"]["log_interval"] = 10**9
    else:
        # With use_eval=False this only triggers a profiler record + save every
        # 1000 loop steps (no evaluation episodes).
        cfg["algo_args"]["train"]["eval_interval"] = 1000
        # Must exceed batch_size; the replay buffer is not robust below it.
        cfg["algo_args"]["train"]["warmup_steps"] = 4000
    out = os.path.join(EXP_ROOT, "configs/bench", f"{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(cfg, open(out, "w"), indent=2)
    return out


def parse_profile(run_dir):
    path = os.path.join(run_dir, "profile.jsonl")
    recs = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def summarize(algo, run_dir, threads):
    recs = parse_profile(run_dir)
    if algo == "happo":
        its = [r for r in recs if r.get("event") == "ppo_iteration"]
        env_steps = sum(r["total_num_steps"] for r in its[-1:]) if its else 0
        # total_num_steps is cumulative at the last iteration
        rollout = sum(r["rollout_s"] for r in its)
        train = sum(r["train_s"] + r["compute_s"] for r in its)
        return {
            "env_steps": env_steps,
            "rollout_s": rollout,
            "train_s": train,
            "fps_rollout": env_steps / rollout if rollout else 0.0,
            "iters": len(its),
        }
    # hasac: consecutive op_interval records
    ints = [r for r in recs if r.get("event") == "op_interval"]
    if not ints:
        return {"env_steps": 0, "fps_rollout": 0.0}
    # Each interval record covers `train_calls` loop steps, each advancing
    # `threads` environments. Using cumulative env_steps deltas would miss the
    # first interval (it starts after warmup), so derive it from train calls.
    env_steps = sum(r["train_calls"] for r in ints) * threads
    env_s = sum(r["env_s"] for r in ints)
    train_s = sum(r["train_s"] for r in ints)
    calls = sum(r["train_calls"] for r in ints)
    return {
        "env_steps": env_steps,
        "rollout_s": env_s,
        "train_s": train_s,
        "fps_rollout": env_steps / env_s if env_s else 0.0,
        "train_calls": calls,
        "intervals": len(ints),
    }


def launch(algo, threads, iters, steps, gpu, tag, episode_length=100):
    if algo == "happo":
        num_steps = episode_length * threads * iters
    else:
        num_steps = steps
    cfg = make_bench_config(algo, tag, episode_length)
    run_dir = os.path.join(EXP_ROOT, "runs", tag)
    extra = ["--num_env_steps", str(num_steps)]
    if algo == "hasac":
        extra += ["--train_interval", "50"]
    cmd = [
        "bash",
        RUN_ONE,
        tag,
        cfg,
        str(gpu),
        str(threads),
        "2",
    ] + extra
    log = open(os.path.join(EXP_ROOT, "runs", "_bench_launcher.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, cwd=ROOT)
    return proc, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["happo", "hasac"], required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[12])
    ap.add_argument("--iters", type=int, default=3, help="HAPPO iterations")
    ap.add_argument("--steps", type=int, default=4000, help="HASAC env steps")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--gpus", type=str, default="0,1,2")
    args = ap.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]

    stamp = time.strftime("%H%M%S")
    results = []
    # groups of `parallel` runs, cycling thread counts
    groups = []
    if args.parallel == 1:
        groups = [[t] for t in args.threads]
    else:
        for t in args.threads:
            groups.append([t] * args.parallel)

    for g in groups:
        procs = []
        for i, threads in enumerate(g):
            tag = f"bench_{args.algo}_t{threads}_p{args.parallel}_{stamp}_{i}"
            proc, run_dir = launch(
                args.algo, threads, args.iters, args.steps, gpus[i % len(gpus)], tag
            )
            procs.append((proc, run_dir, threads, tag))
        for proc, run_dir, threads, tag in procs:
            proc.wait()
            s = summarize(args.algo, run_dir, threads)
            s.update({"algo": args.algo, "threads": threads, "parallel": args.parallel, "tag": tag})
            results.append(s)
            print(json.dumps(s), flush=True)

    out = os.path.join(EXP_ROOT, "analysis", f"bench_{args.algo}_p{args.parallel}_{stamp}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
