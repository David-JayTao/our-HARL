#!/usr/bin/env python3
"""Sequential-per-lane campaign scheduler.

Reads configs/campaign_plan.json and manifests/experiments.csv, then keeps
`lanes` experiments running concurrently: each lane executes its queue
one job at a time. Writes status to manifests/campaign_status.json.

This scheduler never modifies training arguments beyond GPU / thread
assignment; each job's config JSON is the traceable source of truth.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
RUN_ONE = os.path.join(EXP, "scripts/run_one.sh")

_ap = argparse.ArgumentParser()
_ap.add_argument("--plan", default=os.path.join(EXP, "configs/campaign_plan.json"))
_ap.add_argument("--manifest", default=os.path.join(EXP, "manifests/experiments.csv"))
_ap.add_argument("--status", default=os.path.join(EXP, "manifests/campaign_status.json"))
_ap.add_argument("--log", default=os.path.join(EXP, "analysis/campaign.log"))
_args, _ = _ap.parse_known_args()
PLAN = _args.plan
MANIFEST = _args.manifest
STATUS = _args.status
LOG = _args.log


def load_manifest():
    with open(MANIFEST) as f:
        return {r["exp_id"]: r for r in csv.DictReader(f)}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def write_status(state):
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATUS)


def main():
    plan = json.load(open(PLAN))
    manifest = load_manifest()
    lanes = plan["lanes"]
    extra_args = plan.get("extra_args", [])
    state = {"started": time.time(), "lanes": {}, "done": False}

    procs = {}
    queues = {}
    for lane in lanes:
        lid = str(lane["lane"])
        queues[lid] = list(lane["queue"])
        state["lanes"][lid] = {
            "gpu": lane["gpu"],
            "threads": lane["threads"],
            "torch_threads": lane["torch_threads"],
            "queue": list(lane["queue"]),
            "running": None,
            "finished": [],
        }

    def launch_next(lid):
        lane = next(x for x in lanes if str(x["lane"]) == lid)
        if not queues[lid]:
            log(f"lane {lid}: queue empty")
            return None
        exp_id = queues[lid].pop(0)
        row = manifest[exp_id]
        cfg = os.path.join(EXP, row["config"])
        tag = f"{exp_id}"
        cmd = [
            "timeout",
            str(plan.get("job_timeout_s", 21600)),
            "bash",
            RUN_ONE,
            tag,
            cfg,
            str(lane["gpu"]),
            str(lane["threads"]),
            str(lane["torch_threads"]),
        ] + extra_args
        log(f"lane {lid}: launching {exp_id} (gpu={lane['gpu']} threads={lane['threads']})")
        proc = subprocess.Popen(cmd, cwd=ROOT)
        state["lanes"][lid]["running"] = exp_id
        state["lanes"][lid]["running_pid"] = proc.pid
        write_status(state)
        return proc

    def handle_term(signum, frame):
        log(f"received signal {signum}; stopping scheduler (children keep running)")
        state["done"] = True
        write_status(state)
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_term)
    signal.signal(signal.SIGINT, handle_term)

    for lane in lanes:
        lid = str(lane["lane"])
        procs[lid] = launch_next(lid)

    while any(p is not None for p in procs.values()):
        for lid in list(procs.keys()):
            proc = procs[lid]
            if proc is None:
                continue
            rc = proc.poll()
            if rc is None:
                continue
            exp_id = state["lanes"][lid]["running"]
            log(f"lane {lid}: {exp_id} finished rc={rc}")
            state["lanes"][lid]["finished"].append(
                {"exp_id": exp_id, "rc": rc, "end": time.time()}
            )
            state["lanes"][lid]["running"] = None
            state["lanes"][lid].pop("running_pid", None)
            write_status(state)
            procs[lid] = launch_next(lid)
        if all(p is None for p in procs.values()):
            break
        time.sleep(5)

    state["done"] = True
    state["end"] = time.time()
    write_status(state)
    log("campaign complete")


if __name__ == "__main__":
    main()
