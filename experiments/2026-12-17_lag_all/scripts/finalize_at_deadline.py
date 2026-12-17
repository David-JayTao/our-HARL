#!/usr/bin/env python3
"""After STOP_TS (23:05 CST), ensure training stopped, freeze monitor, regenerate data/figures."""
import os, subprocess, sys, time
from datetime import datetime
EXP="/root/autodl-tmp/our-HARL/experiments/2026-12-17_lag_all"
STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
LOG=os.path.join(EXP,"manifests/finalize.log")
def log(m):
    line=f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    with open(LOG,"a") as f: f.write(line+"\n")
    print(line,flush=True)
log("finalize armed for 23:05:30")
while time.time()<STOP_TS+30: time.sleep(5)
log("at deadline: ensuring all experiments stopped")
for pat in ["iclr_hasac_s1_10m","iclr_happo_s1_10m","lag10_"]:
    subprocess.run(["pkill","-TERM","-f",pat],check=False)
time.sleep(4)
for pat in ["iclr_hasac_s1_10m","iclr_happo_s1_10m","lag10_"]:
    subprocess.run(["pkill","-KILL","-f",pat],check=False)
log("stopping monitor/scheduler processes")
for pat in ["monitor_campaign.py","launch_lanes4.py","launch_lanes3.py","launch_lanes2.py"]:
    subprocess.run(["pkill","-TERM","-f",pat],check=False)
time.sleep(1)
log("running collect_results.py")
subprocess.run([sys.executable,os.path.join(EXP,"scripts/collect_results.py")],cwd=EXP,check=False)
log("running make_figures.py")
subprocess.run([sys.executable,os.path.join(EXP,"scripts/make_figures.py")],cwd=EXP,check=False)
open(os.path.join(EXP,"data/FINALIZE_DONE.txt"),"w").write(datetime.now().isoformat()+"\n")
log("finalize done")
