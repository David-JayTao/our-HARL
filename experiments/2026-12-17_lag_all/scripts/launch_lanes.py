#!/usr/bin/env python3
"""Lane scheduler for 2026-12-17 all-LAG campaign.
Runs each lane sequentially; 5 lanes (official LAG tasks) + 2 ICLR 10M lanes.
At STOP_TS (23:05 CST) terminates all active runs; writes status JSON.
"""
import csv, json, os, signal, subprocess, sys, time
from datetime import datetime
ROOT="/root/autodl-tmp/our-HARL"
EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
RUN_ONE=os.path.join(EXP,"scripts/run_one.sh")
PLAN=os.path.join(EXP,"configs/campaign_plan.json")
MANIFEST=os.path.join(EXP,"manifests/experiments.csv")
STATUS=os.path.join(EXP,"manifests/campaign_status.json")
LOG=os.path.join(EXP,"manifests/campaign.log")
STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
def log(msg):
    line=f"[{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line,flush=True); os.makedirs(os.path.dirname(LOG),exist_ok=True)
    with open(LOG,"a") as f: f.write(line+"\n")
def write_status(state):
    tmp=STATUS+".tmp"
    with open(tmp,"w") as f: json.dump(state,f,indent=2,ensure_ascii=False)
    os.replace(tmp,STATUS)
def main():
    plan=json.load(open(PLAN)); manifest={r["exp_id"]:r for r in csv.DictReader(open(MANIFEST))}
    lanes=plan["lanes"]; state={"started":time.time(),"lanes":{},"done":False}
    queues={}; procs={}
    for lane in lanes:
        lid=str(lane["lane"]); queues[lid]=list(lane["queue"])
        state["lanes"][lid]={"gpu":lane["gpu"],"threads":lane["threads"],"torch_threads":lane["torch_threads"],"queue":list(lane["queue"]),"running":None,"finished":[]}
    by_id={str(l["lane"]):l for l in lanes}
    def launch_next(lid):
        if time.time()>=STOP_TS: return None
        if not queues[lid]: return None
        exp_id=queues[lid].pop(0); row=manifest[exp_id]; cfg=os.path.join(EXP,row["config"])
        lane=by_id[lid]
        cmd=["bash",RUN_ONE,exp_id,cfg,str(lane["gpu"]),str(lane["threads"]),str(lane["torch_threads"])]
        log(f"lane {lid}: launching {exp_id} gpu={lane['gpu']} threads={lane['threads']}")
        p=subprocess.Popen(cmd,cwd=ROOT)
        state["lanes"][lid]["running"]=exp_id; state["lanes"][lid]["running_pid"]=p.pid; write_status(state)
        return p
    for lid in queues: procs[lid]=launch_next(lid)
    stopped=False
    while any(p is not None for p in procs.values()):
        if time.time()>=STOP_TS and not stopped:
            log("STOP_TS reached: terminating active campaign processes")
            # kill by exp name pattern in /proc via pkill
            for lid,lane in state["lanes"].items():
                exp=lane.get("running")
                if exp:
                    subprocess.run(["pkill","-TERM","-f",exp],check=False)
            stopped=True
        for lid in list(procs.keys()):
            p=procs[lid]
            if p is None: continue
            rc=p.poll()
            if rc is None: continue
            exp_id=state["lanes"][lid]["running"]
            log(f"lane {lid}: {exp_id} finished rc={rc} wall_from_scheduler={time.time()-state['started']:.1f}s")
            state["lanes"][lid]["finished"].append({"exp_id":exp_id,"rc":rc,"end":time.time()})
            state["lanes"][lid]["running"]=None; state["lanes"][lid].pop("running_pid",None); write_status(state)
            procs[lid]=launch_next(lid)
        if all(p is None for p in procs.values()): break
        time.sleep(5)
    state["done"]=True; state["end"]=time.time(); write_status(state); log("campaign scheduler complete")
if __name__=="__main__":
    signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))
    main()
