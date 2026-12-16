#!/usr/bin/env python3
"""Monitor the three ICLR 2024 Fig. 10(c) runs, snapshot checkpoints, refresh progress.md.

Runs forever until stopped. Every 30s:
- reads latest progress.txt / profile.jsonl per algo
- snapshots models dir when a new eval step appears
- appends throughput_<algo>.csv and system_monitor.csv
- rewrites progress.md (human-readable status)
"""
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/iclr2024_lag_fig10c")
ALGOS = ["mappo", "happo", "hasac"]
TARGET = 10_000_000
START_TS = datetime(2026, 12, 17, 3, 31, 34).timestamp()
DEADLINE_TS = START_TS + 20 * 3600
STOP_TS = DEADLINE_TS - 30 * 60
STATE_PATH = os.path.join(EXP, "logs/monitor_state.json")
TICK = 30


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def latest_run(algo):
    pat = os.path.join(EXP, "logs", algo, "lag", "MultipleCombat-2v2", "NoWeapon",
                       "vsBaseline", algo, f"{algo}_seed1", "seed-*")
    pats = sorted(glob.glob(pat), key=os.path.getmtime)
    return pats[-1] if pats else None


def read_progress(run):
    rows = []
    p = os.path.join(run, "progress.txt") if run else None
    if not p or not os.path.exists(p):
        return rows
    for line in open(p):
        a = line.strip().split(",")
        if len(a) >= 2:
            try:
                rows.append({"step": int(float(a[0])), "reward": float(a[1]),
                             "length": float(a[2]) if len(a) > 2 else None})
            except ValueError:
                pass
    return rows


def read_profile(algo):
    p = os.path.join(EXP, "logs", algo, "profile.jsonl")
    last = {}
    last_eval = None
    if not os.path.exists(p):
        return last
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            ev = r.get("event")
            if ev in ("ppo_iteration", "op_interval"):
                last = r
            if r.get("eval_s", 0) and r.get("eval_s", 0) > 0:
                last_eval = r
    return last


def process_state(algo):
    code = os.path.join(EXP, "logs", algo, "exit_code")
    if os.path.exists(code):
        return "finished " + open(code).read().strip()
    try:
        out = subprocess.check_output(["pgrep", "-f", f"{algo}-lag-{algo}_seed1"],
                                      text=True).strip()
        return "running pid=" + out.split()[0] if out else "not running"
    except subprocess.CalledProcessError:
        return "not running"


def snapshot_checkpoint(algo, run, step, state):
    key = f"{algo}:{step}"
    dst = os.path.join(EXP, "checkpoints", algo, f"step_{step:08d}")
    if key in state.get("snapshots", []) and os.path.isdir(dst):
        return False
    src = os.path.join(run, "models") if run else None
    if not src or not os.path.isdir(src):
        return False
    files = glob.glob(os.path.join(src, "*.pt"))
    if not files:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.rename(tmp, dst)
    with open(os.path.join(EXP, "checkpoints", algo, "latest.txt"), "w") as f:
        f.write(dst + "\n")
    state.setdefault("snapshots", []).append(key)
    return True


def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()
        return [x.strip() for x in out]
    except Exception:
        return []


def cpu_cores(last_usage, last_t):
    try:
        txt = open("/sys/fs/cgroup/cpu.stat").read()
        m = re.search(r"usage_usec\s+(\d+)", txt)
        usage = int(m.group(1)) / 1e6
        t = time.time()
        if last_usage is None or last_t is None:
            return None, usage, t
        cores = (usage - last_usage) / max(1e-6, t - last_t)
        return cores, usage, t
    except Exception:
        return None, last_usage, last_t


def mem_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


def cgroup_mem_gb():
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read()) / 2**30
        lim = int(open("/sys/fs/cgroup/memory.max").read()) / 2**30
        return round(cur, 2), round(lim, 2)
    except Exception:
        return None, None


def main():
    os.makedirs(os.path.join(EXP, "logs"), exist_ok=True)
    state = {}
    if os.path.exists(STATE_PATH):
        try:
            state = json.load(open(STATE_PATH))
        except Exception:
            state = {}
    last_usage, last_t = None, None
    sys_path = os.path.join(EXP, "logs/system_monitor.csv")
    sys_new = not os.path.exists(sys_path)
    sys_f = open(sys_path, "a", newline="")
    sys_w = csv.writer(sys_f)
    if sys_new:
        sys_w.writerow(["time", "gpu0_util", "gpu0_mem_mb", "cpu_cores_used",
                        "load1", "mem_avail_gb", "cgroup_mem_gb", "cgroup_mem_limit_gb"])
    thr_files = {}
    for a in ALGOS:
        p = os.path.join(EXP, "logs", f"throughput_{a}.csv")
        new = not os.path.exists(p)
        f = open(p, "a", newline="")
        w = csv.writer(f)
        if new:
            w.writerow(["time", "env_steps", "eval_count", "last_eval_step",
                        "last_eval_reward", "rollout_s", "train_s", "eval_s",
                        "rate_fps", "eta_hours", "process"])
        thr_files[a] = (f, w)
    while True:
        tstr = now_str()
        now = time.time()
        run_info = {}
        cores, last_usage, last_t = cpu_cores(last_usage, last_t)
        gpus = gpu_info()
        g0 = gpus[0].split(",") if gpus else ["0", "?", "?"]
        try:
            load1 = float(open("/proc/loadavg").read().split()[0])
        except Exception:
            load1 = None
        cg_mem, cg_lim = cgroup_mem_gb()
        sys_w.writerow([tstr, g0[1], g0[2], None if cores is None else round(cores, 2),
                        load1, mem_avail_gb(), cg_mem, cg_lim])
        sys_f.flush()

        for algo in ALGOS:
            run = latest_run(algo)
            prog = read_progress(run)
            prof = read_profile(algo)
            state_proc = process_state(algo)
            # refresh snapshot when new eval appears (settle 3s after first detection)
            n_eval = len(prog)
            prev = state.get("eval_count", {}).get(algo, 0)
            if n_eval > prev and prog:
                time.sleep(3)
                snap_step = prog[-1]["step"]
                if algo == "hasac" and snap_step >= 10000:
                    snap_step = snap_step - 10000
                snapshot_checkpoint(algo, run, snap_step, state)
                state.setdefault("eval_count", {})[algo] = n_eval
                json.dump(state, open(STATE_PATH, "w"), indent=1)
            elif n_eval > state.get("eval_count", {}).get(algo, 0):
                state.setdefault("eval_count", {})[algo] = n_eval

            if prof:
                if algo == "hasac":
                    # harness env_steps includes 10K warmup; show training env steps
                    steps = prof.get("env_steps", 0)
                    if steps and steps >= 10000:
                        steps = steps - 10000
                    rollout_s = prof.get("env_s")
                    train_s = prof.get("train_s")
                    eval_s = prof.get("eval_s")
                else:
                    steps = prof.get("total_num_steps", 0)
                    rollout_s = prof.get("rollout_s")
                    train_s = prof.get("train_s")
                    eval_s = prof.get("eval_s")
                elapsed = prof.get("elapsed_s", 0)
                rate = steps / elapsed if elapsed else None
            else:
                steps, rollout_s, train_s, eval_s, rate = 0, None, None, None, None
            eta = ((TARGET - steps) / rate / 3600) if rate and rate > 0 and steps < TARGET else 0.0
            last_ev = prog[-1] if prog else None
            last_ev_step = ""
            if last_ev:
                last_ev_step = last_ev["step"]
                if algo == "hasac" and last_ev_step >= 10000:
                    last_ev_step = last_ev_step - 10000
            w = thr_files[algo][1]
            w.writerow([tstr, steps, n_eval, last_ev_step,
                        last_ev["reward"] if last_ev else "", rollout_s, train_s,
                        eval_s, None if rate is None else round(rate, 2), round(eta, 2),
                        state_proc])
            thr_files[algo][0].flush()
            last_ev_aligned = None
            if last_ev:
                last_ev_aligned = dict(last_ev)
                if algo == "hasac" and last_ev_aligned["step"] >= 10000:
                    last_ev_aligned["step"] = last_ev_aligned["step"] - 10000
            run_info[algo] = {
                "run": run, "steps": steps, "rate": rate, "eta": eta,
                "last_eval": last_ev_aligned, "n_eval": n_eval, "proc": state_proc,
                "rollout_s": rollout_s, "train_s": train_s, "eval_s": eval_s,
            }

        # refresh progress.md
        lines = []
        lines.append("# ICLR 2024 HASAC Figure 10(c) 复现进度\n")
        lines.append(f"- 更新时间：{tstr} CST")
        lines.append(f"- START_TIME：{datetime.fromtimestamp(START_TS).strftime('%Y-%m-%d %H:%M:%S')} CST")
        lines.append(f"- 硬截止：{datetime.fromtimestamp(DEADLINE_TS).strftime('%Y-%m-%d %H:%M:%S')} CST（START+20h）")
        lines.append(f"- 计划停止训练：{datetime.fromtimestamp(STOP_TS).strftime('%Y-%m-%d %H:%M:%S')} CST")
        lines.append("- 任务：LAG Cooperative Non-weapon（2 agents，`2v2/NoWeapon/vsBaseline`），"
                     "MAPPO/HAPPO/HASAC 各 10,000,000 env steps，seed=1。")
        lines.append("")
        lines.append("| 算法 | 当前 env steps | 目标 | 最近评估步 | 最近评估回报 | 最近吞吐 (steps/s) | 已运行 | 预计剩余 | 进程状态 | 最近 checkpoint |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for algo in ALGOS:
            r = run_info[algo]
            ev = r["last_eval"]
            ck = ""
            lt = os.path.join(EXP, "checkpoints", algo, "latest.txt")
            if os.path.exists(lt):
                ck = os.path.basename(open(lt).read().strip())
            elapsed_h = (r["steps"] / r["rate"] / 3600) if r["rate"] else None
            lines.append(
                f"| {algo.upper()} | {r['steps']:,} | {TARGET:,} | "
                f"{ev['step'] if ev else '—'} | "
                f"{('%.3f' % ev['reward']) if ev else '—'} | "
                f"{('%.1f' % r['rate']) if r['rate'] else '—'} | "
                f"{('%.2fh' % elapsed_h) if elapsed_h else '—'} | "
                f"{('%.2fh' % r['eta']) if r['rate'] else '—'} | {r['proc']} | {ck or '—'} |")
        lines.append("")
        lines.append(f"## 系统快照（{tstr}）")
        lines.append(f"- GPU0 util={g0[1]}%，显存={g0[2]} MiB；cgroup CPU cores≈"
                     f"{'—' if cores is None else round(cores,2)}/16；"
                     f"cgroup 内存={cg_mem} GiB / {cg_lim} GiB；host load1={load1}")
        lines.append("")
        lines.append("## 异常扫描（stdout 尾部）")
        for algo in ALGOS:
            sp = os.path.join(EXP, "logs", algo, "stdout.log")
            if not os.path.exists(sp):
                lines.append(f"- {algo.upper()}: stdout.log 尚未生成")
                continue
            try:
                sz = os.path.getsize(sp)
                with open(sp, "rb") as f:
                    f.seek(max(0, sz - 200000))
                    tail = f.read().decode("utf-8", errors="ignore")
                hits = re.findall(r"Traceback|RuntimeError|CUDA out of memory|OOM|NaN|\bnan\b", tail)
                # ignore normal JSBSim banner / harmless strings; report counts + last matching line
                lastline = ""
                for ln in tail.splitlines():
                    if re.search(r"Traceback|RuntimeError|CUDA out of memory|NaN", ln):
                        lastline = ln[:200]
                lines.append(f"- {algo.upper()}: 命中关键词 {len(hits)} 次" +
                             (f"；最后匹配行：`{lastline}`" if lastline else "；未见 Traceback/OOM/NaN"))
            except Exception as e:
                lines.append(f"- {algo.upper()}: 读取 stdout 尾部失败：{e}")
        lines.append("")
        lines.append("## 说明")
        lines.append("- 评估协议：MAPPO/HAPPO 每 500,000 env steps、20 回合/10 线程；"
                     "HASAC 每 200,000 env steps（加 10K warmup）、40 回合/20 线程。")
        lines.append("- 评估环境 reset 固定、策略确定性，同一评估点的回合是重复轨迹；"
                     "单 seed 曲线不含跨 seed 方差。")
        lines.append("- 评估值来自各 run 的 `progress.txt`；吞吐来自 `profile.jsonl` 的 wall-clock。")
        lines.append("- HARL 仅保存 actor/critic/value_normalizer 权重，不保存 optimizer、"
                     "replay buffer、RNG 与步数，无法无损续训；每 0.5M/0.2M 步已快照到 "
                     "`checkpoints/<algo>/step_*`。")
        lines.append("- 原始日志：`logs/<algo>/`；检查点：`checkpoints/<algo>/`；"
                     "吞吐：`logs/throughput_<algo>.csv`；系统：`logs/system_monitor.csv`。")
        tmp = os.path.join(EXP, "progress.md.tmp")
        open(tmp, "w").write("\n".join(lines) + "\n")
        os.replace(tmp, os.path.join(EXP, "progress.md"))
        time.sleep(TICK)


if __name__ == "__main__":
    main()
