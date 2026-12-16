#!/usr/bin/env python3
"""Short 3-concurrent probe to measure per-algorithm and aggregate throughput.

Each algorithm runs 20,000 env steps with evaluation disabled:
- MAPPO/HAPPO: 1 iteration (20 threads x 1000 steps)
- HASAC: warmup 10,000 + 1,000 loops x 20 steps = 20,000 training steps;
  profile event every 500 loops (eval_interval=500) yields a steady-state rate.
Logs go to logs/bench_conc/. This is a throughput probe only, not formal data.
"""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/iclr2024_lag_fig10c")
ALGOS = ["mappo", "happo", "hasac"]
LOGDIR = os.path.join(EXP, "logs/bench_conc")
os.makedirs(LOGDIR, exist_ok=True)


def main():
    # clean only probe outputs (never formal logs)
    for p in glob.glob(os.path.join(LOGDIR, "*")):
        if os.path.isfile(p):
            os.remove(p)
    for a in ALGOS:
        prof = os.path.join(EXP, "logs", f"bench_conc_{a}_profile.jsonl")
        if os.path.exists(prof):
            os.remove(prof)
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    procs = {}
    t0 = time.time()
    for a in ALGOS:
        prof = os.path.join(EXP, "logs", f"bench_conc_{a}_profile.jsonl")
        e = env.copy()
        e["HARL_PROFILE_JSONL"] = prof
        cmd = [sys.executable, "examples/train.py", "--load_config",
               os.path.join(EXP, f"configs/{a}_seed1.json"),
               "--exp_name", f"conc_{a}", "--log_dir", LOGDIR,
               "--num_env_steps", "20000", "--use_eval", "False"]
        cmd += ["--eval_interval", "500" if a == "hasac" else "1000"]
        out = open(os.path.join(EXP, "logs", f"bench_conc_{a}.log"), "w")
        p = subprocess.Popen(cmd, cwd=ROOT, env=e, stdout=out, stderr=subprocess.STDOUT)
        procs[a] = (p, prof, t0, out)
        print(f"launched {a} pid={p.pid}", flush=True)
    results = {}
    for a in ALGOS:
        p, prof, _, out = procs[a]
        rc = p.wait()
        out.close()
        wall = time.time() - t0
        events = []
        if os.path.exists(prof):
            with open(prof) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("event") in ("ppo_iteration", "op_interval"):
                        events.append(r)
        if a == "hasac":
            if len(events) >= 2:
                e0, e1 = events[-2], events[-1]
                dsteps = e1["env_steps"] - e0["env_steps"]
                dt = e1["elapsed_s"] - e0["elapsed_s"]
                rate = dsteps / dt if dt > 0 else None
                train_s = e1.get("train_s", 0)
                env_s = e1.get("env_s", 0)
                info = f"steady_delta_steps={dsteps} dt={dt:.2f}s env_s={env_s:.2f} train_s={train_s:.2f}"
            else:
                rate = None
                info = f"events={len(events)}"
        else:
            if events:
                ev = events[-1]
                rate = ev["total_num_steps"] / ev["elapsed_s"] if ev.get("elapsed_s") else None
                info = (f"rollout_s={ev.get('rollout_s'):.2f} compute_s={ev.get('compute_s'):.2f} "
                        f"train_s={ev.get('train_s'):.2f} elapsed_s={ev.get('elapsed_s'):.2f}")
            else:
                rate = None
                info = "no events"
        results[a] = {"rc": rc, "wall_s": round(wall, 2), "rate_fps": round(rate, 1) if rate else None, "info": info}
        print(a, results[a], flush=True)
    total = sum(v["rate_fps"] or 0 for v in results.values())
    print("aggregate_steady_fps", round(total, 1))
    with open(os.path.join(EXP, "logs", "bench_conc_summary.json"), "w") as f:
        json.dump({"results": results, "aggregate_steady_fps": round(total, 1)}, f, indent=2)


if __name__ == "__main__":
    main()
