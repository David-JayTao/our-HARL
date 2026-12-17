#!/usr/bin/env python3
"""When HAPPO (stage 2) appears, lower its nice to 3 (same scheduling treatment
as MAPPO workers) so slower HASAC keeps more CPU. Scheduling only; no config/
numerical change. Logs to logs/renice_scheduling.log and exits."""
import os
import subprocess
import time
from datetime import datetime

EXP = "/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
LOG = os.path.join(EXP, "logs", "renice_scheduling.log")
PAT = "happo-lag-happo_seed1"
STOP_TS = datetime(2026, 12, 17, 23, 1, 34).timestamp()


def pids():
    try:
        out = subprocess.check_output(["pgrep", "-f", PAT], text=True).strip().split()
        return [int(x) for x in out]
    except subprocess.CalledProcessError:
        return []


def main():
    while time.time() < STOP_TS:
        ps = pids()
        if len(ps) >= 3:
            done = 0
            pinned = 0
            for p in ps:
                r = subprocess.run(["renice", "-n", "3", "-p", str(p)],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    done += 1
                r2 = subprocess.run(["taskset", "-a", "-pc", "0-13", str(p)],
                                    capture_output=True, text=True)
                if r2.returncode == 0:
                    pinned += 1
            with open(LOG, "a") as f:
                f.write(f"[{datetime.now().isoformat(timespec='seconds')}] "
                        f"HAPPO detected ({len(ps)} procs); reniced {done} to nice 3; "
                        f"pinned {pinned} procs to CPUs 0-13 (HASAC main keeps 14-15)\n")
            return 0
        time.sleep(10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
