#!/usr/bin/env python3
"""Ensure all campaign training processes stop at STOP_TS (23:05 CST)."""
import csv, os, subprocess, time
from datetime import datetime
EXP="/root/autodl-tmp/our-HARL/experiments/2026-12-17_lag_all"
STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
LOG=os.path.join(EXP,"manifests/deadline_watchdog.log")
def log(m):
    line=f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    with open(LOG,"a") as f: f.write(line+"\n")
    print(line,flush=True)
log(f"deadline watchdog armed for 2026-12-17 23:05:00 CST (now {datetime.now().strftime('%H:%M:%S')})")
while time.time()<STOP_TS:
    time.sleep(10)
log("STOP_TS reached: terminating all campaign experiment processes")
rows=list(csv.DictReader(open(os.path.join(EXP,"manifests/experiments.csv"))))
for r in rows:
    subprocess.run(["pkill","-TERM","-f",r["exp_id"]],check=False)
time.sleep(5)
for r in rows:
    subprocess.run(["pkill","-KILL","-f",r["exp_id"]],check=False)
log("termination sweep done")
