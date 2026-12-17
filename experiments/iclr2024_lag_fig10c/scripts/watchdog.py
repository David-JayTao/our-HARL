#!/usr/bin/env python3
"""Background watchdog for the formal 10M runs.

- Waits while training processes are alive.
- If any run exits with nonzero rc -> exits immediately (so the session is notified).
- If all three exit_code files exist -> runs plot_results + archive manifest, exits 0.
- At STOP_TIME (2026-12-17 23:01:34 CST) -> calls stop_training.sh, exports data,
  plots figures and archive manifest, exits 0 (deadline safety net).
"""
import os
import subprocess
import sys
import time
from datetime import datetime

EXP = "/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
ALGOS = ["mappo", "happo", "hasac"]
STOP_TS = datetime(2026, 12, 17, 23, 1, 34).timestamp()
LOG = os.path.join(EXP, "logs", "watchdog.log")


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def rc_of(a):
    p = os.path.join(EXP, "logs", a, "exit_code")
    if not os.path.exists(p):
        return None
    raw = open(p).read().strip()
    return raw[3:] if raw.startswith("RC=") else raw


def main():
    started = False
    while True:
        now = time.time()
        rcs = {a: rc_of(a) for a in ALGOS}
        any_started = any(os.path.exists(os.path.join(EXP, "logs", a, "launch.log"))
                          for a in ALGOS)
        started = started or any_started
        nonzero = {a: rc for a, rc in rcs.items() if rc is not None and rc != "0"}
        if nonzero:
            log(f"ERROR nonzero exit_code: {nonzero}")
            return 2
        if all(rc is not None for rc in rcs.values()):
            log(f"all runs exited: {rcs}")
            break
        if now >= STOP_TS:
            log("STOP_TIME reached; stopping training (deadline safety net)")
            subprocess.run(["bash", os.path.join(EXP, "scripts", "stop_training.sh")],
                           check=False)
            time.sleep(5)
            break
        time.sleep(20)
    # final export
    log("running plot_results.py")
    subprocess.run([sys.executable, os.path.join(EXP, "scripts", "plot_results.py")],
                   cwd=EXP, check=False)
    log("running make_archive_manifest.py")
    subprocess.run([sys.executable, os.path.join(EXP, "scripts", "make_archive_manifest.py")],
                   cwd=EXP, check=False)
    log("watchdog done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
