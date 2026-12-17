#!/usr/bin/env python3
"""Scheme B stager: after MAPPO finishes successfully, launch HAPPO detached.

HASAC and MAPPO run concurrently first; HAPPO waits (20 rollout workers + 10
eval workers) until MAPPO's exit_code == 0, then starts with the same
run_train.sh / config / seed. Monitor and watchdog are already running.
"""
import os
import subprocess
import time
from datetime import datetime

EXP = "/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
LOG = os.path.join(EXP, "logs", "stage2_stager.log")
STOP_TS = datetime(2026, 12, 17, 23, 1, 34).timestamp()


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def main():
    mappo_rc_path = os.path.join(EXP, "logs", "mappo", "exit_code")
    happo_rc_path = os.path.join(EXP, "logs", "happo", "exit_code")
    while time.time() < STOP_TS:
        if os.path.exists(mappo_rc_path):
            rc = open(mappo_rc_path).read().strip()
            if rc.startswith("RC="):
                rc = rc[3:]
            if rc != "0":
                log(f"MAPPO exited rc={rc}; not launching HAPPO")
                return 1
            if os.path.exists(happo_rc_path):
                log("HAPPO already has exit_code; stager nothing to do")
                return 0
            log("MAPPO finished rc=0; launching HAPPO (stage 2)")
            wrapper = os.path.join(EXP, "logs", "happo", "wrapper.log")
            with open(wrapper, "a") as wf:
                p = subprocess.Popen(
                    ["bash", os.path.join(EXP, "scripts", "run_train.sh"), "happo"],
                    stdout=wf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True)
            with open(os.path.join(EXP, "logs", "happo", "launcher.pid"), "w") as f:
                f.write(str(p.pid) + "\n")
            with open(os.path.join(EXP, "logs", "formal_launch.log"), "a") as f:
                f.write(f"stage2_happo_launched={datetime.now().isoformat(timespec='seconds')} "
                        f"pid={p.pid} after mappo rc=0\n")
            log(f"HAPPO launched pid={p.pid}")
            return 0
        time.sleep(20)
    log("STOP_TIME reached before MAPPO finished; stager exiting without launching HAPPO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
