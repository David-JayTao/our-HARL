#!/usr/bin/env python3
"""Adopt running lanes and continue with balanced queues (campaign_plan_v2)."""
import csv, json, os, signal, subprocess, sys, time
from datetime import datetime
ROOT="/root/autodl-tmp/our-HARL"; EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
RUN_ONE=os.path.join(EXP,"scripts/run_one.sh"); PLAN=os.path.join(EXP,"configs/campaign_plan_v2.json")
MANIFEST=os.path.join(EXP,"manifests/experiments.csv"); STATUS=os.path.join(EXP,"manifests/campaign_status_v2.json")
LOG=os.path.join(EXP,"manifests/campaign.log"); STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
def log(m):
    line=f"[{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}] {m}"; print(line,flush=True)
    with open(LOG,"a") as f: f.write(line+"\n")
def write(s):
    tmp=STATUS+".tmp"; json.dump(s,open(tmp,"w"),indent=2,ensure_ascii=False); os.replace(tmp,STATUS)
def exited(exp):
    p=os.path.join(EXP,"runs",exp,"exit_code")
    if os.path.exists(p):
        raw=open(p).read().strip(); return raw[3:] if raw.startswith("RC=") else raw
    return None
def main():
    plan=json.load(open(PLAN)); manifest={r["exp_id"]:r for r in csv.DictReader(open(MANIFEST))}
    lanes=plan["lanes"]; state={"started":time.time(),"lanes":{},"done":False}; queues={}; procs={}
    by_id={}
    for lane in lanes:
        lid=str(lane["lane"]); by_id[lid]=lane
        active=lane.get("active")
        queues[lid]=list(lane.get("queue",[]))
        state["lanes"][lid]={"gpu":lane["gpu"],"threads":lane["threads"],"torch_threads":lane["torch_threads"],"running":active,"queue":list(queues[lid]),"finished":[]}
    write(state)
    def launch_next(lid):
        if time.time()>=STOP_TS or not queues[lid]: return None
        exp=queues[lid].pop(0); row=manifest[exp]; lane=by_id[lid]; cfg=os.path.join(EXP,row["config"])
        cmd=["bash",RUN_ONE,exp,cfg,str(lane["gpu"]),str(lane["threads"]),str(lane["torch_threads"])]
        log(f"v2 lane {lid}: launching {exp} gpu={lane['gpu']} threads={lane['threads']}")
        p=subprocess.Popen(cmd,cwd=ROOT); state["lanes"][lid]["running"]=exp; state["lanes"][lid]["running_pid"]=p.pid; write(state); return p
    # first launch any lane without active
    for lid in queues:
        if state["lanes"][lid]["running"] is None:
            procs[lid]=launch_next(lid)
        else:
            procs[lid]=None  # adopted external; poll by exit_code
    stopped=False
    while True:
        if time.time()>=STOP_TS and not stopped:
            log("v2 STOP_TS reached: terminating active campaign processes")
            for lid,l in state["lanes"].items():
                if l.get("running"): subprocess.run(["pkill","-TERM","-f",l["running"]],check=False)
            stopped=True
        any_active=False
        for lid in list(queues.keys()):
            st=state["lanes"][lid]; exp=st.get("running")
            if exp is None:
                # try launch if queue
                p=procs.get(lid)
                if p is not None:
                    rc=p.poll()
                    if rc is None: any_active=True; continue
                    procs[lid]=None
                if queues[lid] and time.time()<STOP_TS:
                    p=launch_next(lid); procs[lid]=p
                    if p is not None: any_active=True
                continue
            rc=exited(exp)
            if rc is not None:
                log(f"v2 lane {lid}: {exp} exited rc={rc}")
                st["finished"].append({"exp_id":exp,"rc":rc,"end":time.time()}); st["running"]=None; st.pop("running_pid",None); write(state)
                procs[lid]=None
                if queues[lid] and time.time()<STOP_TS:
                    p=launch_next(lid); procs[lid]=p
                    if p is not None: any_active=True
            else:
                # if no process alive and no exit_code (killed), mark lost
                try:
                    out=subprocess.check_output(["pgrep","-f",exp],text=True).strip()
                except subprocess.CalledProcessError:
                    out=""
                if not out:
                    # wait a moment for exit_code write
                    time.sleep(2)
                    rc2=exited(exp)
                    if rc2 is not None:
                        log(f"v2 lane {lid}: {exp} exited(rc={rc2})")
                        st["finished"].append({"exp_id":exp,"rc":rc2,"end":time.time()}); st["running"]=None; write(state)
                        if queues[lid] and time.time()<STOP_TS:
                            p=launch_next(lid); procs[lid]=p
                            if p is not None: any_active=True
                    elif time.time()>=STOP_TS:
                        pass
                    else:
                        any_active=True  # startup race; keep waiting
                else:
                    any_active=True
        if not any_active and all(state["lanes"][lid]["running"] is None and not queues[lid] for lid in queues):
            break
        if stopped and not any_active: break
        time.sleep(5)
    state["done"]=True; state["end"]=time.time(); write(state); log("v2 scheduler complete")
    return 0
if __name__=="__main__":
    signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))
    sys.exit(main())
