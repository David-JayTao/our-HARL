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
import threading
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/iclr2024_lag_fig10c")
ALGOS = ["mappo", "happo", "hasac"]
LOGDIR = os.path.join(EXP, "logs/bench_conc")
os.makedirs(LOGDIR, exist_ok=True)


def main():
    algos = sys.argv[1:] if len(sys.argv) > 1 else ALGOS
    tag = "_".join(algos)
    # clean only probe outputs (never formal logs)
    for p in glob.glob(os.path.join(LOGDIR, "*")):
        if os.path.isfile(p):
            os.remove(p)
    for a in algos:
        prof = os.path.join(EXP, "logs", f"bench_conc_{a}_profile.jsonl")
        if os.path.exists(prof):
            os.remove(prof)
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    sys_samples = []
    stop_flag = {"stop": False}
    # CPU / memory baseline for delta-based cgroup core usage
    try:
        txt = open("/sys/fs/cgroup/cpu.stat").read()
        import re
        base_usage = int(re.search(r"usage_usec\s+(\d+)", txt).group(1)) / 1e6
    except Exception:
        base_usage = None
    t_sample0 = time.time()

    def sampler():
        while not stop_flag["stop"]:
            try:
                g = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True).strip().split(",")
                gpu_mem, gpu_util = float(g[0]), float(g[1])
            except Exception:
                gpu_mem, gpu_util = None, None
            try:
                txt = open("/sys/fs/cgroup/cpu.stat").read()
                import re
                usage = int(re.search(r"usage_usec\s+(\d+)", txt).group(1)) / 1e6
                cg_mem = int(open("/sys/fs/cgroup/memory.current").read()) / 2**30
                cores = (usage - base_usage) / max(1e-6, time.time() - t_sample0) if base_usage is not None else None
            except Exception:
                usage, cg_mem, cores = None, None, None
            sys_samples.append({"t": round(time.time() - t0, 1),
                                "gpu_mem_mib": gpu_mem, "gpu_util": gpu_util,
                                "cgroup_cores_avg": None if cores is None else round(cores, 2),
                                "cgroup_mem_gb": None if cg_mem is None else round(cg_mem, 2)})
            time.sleep(2)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    procs = {}
    t0 = time.time()
    for a in algos:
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
    for a in algos:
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
    stop_flag["stop"] = True
    time.sleep(0.1)
    total = sum(v["rate_fps"] or 0 for v in results.values())
    peak_cores = max([x["cgroup_cores_avg"] or 0 for x in sys_samples] or [0])
    peak_mem = max([x["cgroup_mem_gb"] or 0 for x in sys_samples] or [0])
    peak_gpu = max([x["gpu_mem_mib"] or 0 for x in sys_samples] or [0])
    summary = {"results": results, "aggregate_steady_fps": round(total, 1),
               "peak_cgroup_cores_avg": peak_cores, "peak_cgroup_mem_gb": peak_mem,
               "peak_gpu_mem_mib": peak_gpu, "system_samples": sys_samples}
    print("aggregate_steady_fps", round(total, 1),
          "peak_cores", peak_cores, "peak_mem_gb", peak_mem, "peak_gpu_mib", peak_gpu)
    with open(os.path.join(EXP, "logs", f"bench_conc_summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
