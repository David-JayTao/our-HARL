#!/usr/bin/env python3
"""Adopt active lanes + global pending queue (v3)."""
import csv, json, os, signal, subprocess, sys, time
from datetime import datetime
ROOT="/root/autodl-tmp/our-HARL"; EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
RUN_ONE=os.path.join(EXP,"scripts/run_one.sh"); MANIFEST=os.path.join(EXP,"manifests/experiments.csv")
STATUS=os.path.join(EXP,"manifests/campaign_status_v4.json"); LOG=os.path.join(EXP,"manifests/campaign.log")
STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
ACTIVE={0:("iclr_happo_s1_10m",0,20),1:("iclr_hasac_s1_10m",1,20),2:("lag10_hasac_nw_vsbase",0,12),
        3:("lag10_hasac_sm_hvsbase",2,12),4:("lag10_hasac_nw_hself",2,12),5:("lag10_hasac_nw_self",2,12),
        6:("lag10_hasac_sm_hself",0,12),7:("lag10_happo_sm_hvsbase",1,12),8:("lag10_happo_nw_hself",1,12)}
PENDING=["lag10_happo_nw_self","lag10_happo_nw_vsbase","lag10_happo_sm_hself"]
def log(m):
    line=f"[{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}] {m}"; print(line,flush=True)
    with open(LOG,"a") as f: f.write(line+"\n")
def write(s):
    tmp=STATUS+".tmp"; json.dump(s,open(tmp,"w"),indent=2,ensure_ascii=False); os.replace(tmp,STATUS)
def rc_of(exp):
    p=os.path.join(EXP,"runs",exp,"exit_code")
    if not os.path.exists(p): return None
    raw=open(p).read().strip(); return raw[3:] if raw.startswith("RC=") else raw
def main():
    manifest={r["exp_id"]:r for r in csv.DictReader(open(MANIFEST))}
    state={"started":time.time(),"lanes":{},"pending":list(PENDING),"done":False}
    for lid,(exp,gpu,thr) in ACTIVE.items():
        state["lanes"][str(lid)]={"gpu":gpu,"threads":thr,"running":exp,"finished":[]}
    write(state); stopped=False; procs={}
    def launch_pending(lid):
        if time.time()>=STOP_TS or not state["pending"]: return None
        exp=state["pending"].pop(0); row=manifest[exp]; lane=state["lanes"][str(lid)]
        gpu=lane["gpu"]; thr=12; lane["threads"]=thr
        cmd=["bash",RUN_ONE,exp,os.path.join(EXP,row["config"]),str(gpu),str(thr),"2"]
        log(f"v4 lane {lid}: launching pending {exp} gpu={gpu} threads={thr}")
        p=subprocess.Popen(cmd,cwd=ROOT); procs[str(lid)]=p
        lane["running"]=exp; lane["running_pid"]=p.pid; write(state); return p
    while True:
        if time.time()>=STOP_TS and not stopped:
            log("v4 STOP_TS reached: terminating active processes")
            for lid,l in state["lanes"].items():
                if l.get("running"): subprocess.run(["pkill","-TERM","-f",l["running"]],check=False)
            stopped=True
        any_active=False
        for lid,l in state["lanes"].items():
            exp=l.get("running")
            if exp is None:
                if state["pending"] and time.time()<STOP_TS:
                    if launch_pending(lid) is not None: any_active=True
                continue
            rc=rc_of(exp)
            if rc is not None:
                log(f"v4 lane {lid}: {exp} exited rc={rc}")
                l["finished"].append({"exp_id":exp,"rc":rc,"end":time.time()}); l["running"]=None; write(state)
                if state["pending"] and time.time()<STOP_TS:
                    if launch_pending(lid) is not None: any_active=True
            else:
                # check if alive
                try: out=subprocess.check_output(["pgrep","-f",exp],text=True).strip()
                except subprocess.CalledProcessError: out=""
                if not out:
                    time.sleep(2)
                    if rc_of(exp) is not None:
                        continue
                    if time.time()<STOP_TS: any_active=True
                else: any_active=True
        if not any_active and not state["pending"]:
            break
        if stopped and not any_active: break
        time.sleep(5)
    state["done"]=True; state["end"]=time.time(); write(state); log("v4 scheduler complete")
    return 0
if __name__=="__main__":
    signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))
    sys.exit(main())
