#!/usr/bin/env python3
"""Monitor 2026-12-17 all-LAG campaign runs; update progress.md, live CSV, snapshots."""
import csv, glob, json, os, re, shutil, subprocess, time
from datetime import datetime
EXP="/root/autodl-tmp/our-HARL/experiments/2026-12-17_lag_all"
STOP_TS=datetime(2026,12,17,23,5,0).timestamp()
STATE=os.path.join(EXP,"manifests/monitor_state.json")
TICK=30
def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def read_manifest():
    return list(csv.DictReader(open(os.path.join(EXP,"manifests/experiments.csv"))))
def latest_progress(exp_id):
    ps=glob.glob(os.path.join(EXP,"runs",exp_id,"results","lag","**","progress.txt"),recursive=True)
    if not ps: return [],None
    p=max(ps,key=os.path.getmtime); rows=[]
    for line in open(p):
        a=line.strip().split(",")
        if len(a)>=2:
            try: rows.append((int(float(a[0])),float(a[1])))
            except: pass
    return rows,p
def profile_events(exp_id):
    p=os.path.join(EXP,"runs",exp_id,"profile.jsonl"); evs=[]
    if os.path.exists(p):
        for line in open(p):
            try: evs.append(json.loads(line))
            except: pass
    return evs
def steps_from_profile(algo,evs):
    key="op_interval" if algo=="hasac" else "ppo_iteration"
    it=[r for r in evs if r.get("event")==key]
    if not it: return 0,0,None
    r=it[-1]
    if algo=="hasac":
        raw=int(r.get("env_steps",0)); steps=max(0,raw-10000)
    else:
        steps=int(r.get("total_num_steps",0))
    return steps, len(it), r.get("elapsed_s")
def proc_state(exp_id):
    p=os.path.join(EXP,"runs",exp_id,"exit_code")
    if os.path.exists(p):
        raw=open(p).read().strip(); return "finished "+(raw[3:] if raw.startswith("RC=") else raw)
    try:
        out=subprocess.check_output(["pgrep","-f",exp_id],text=True).strip().split()
        return "running" if out else "not running"
    except subprocess.CalledProcessError: return "not running"
def snapshot(exp_id,step,state):
    key=f"{exp_id}:{step}"
    if key in state.get("snapshots",[]): return
    # find models dir in run results
    ms=glob.glob(os.path.join(EXP,"runs",exp_id,"results","lag","**","models"),recursive=True)
    if not ms: return
    src=max(ms,key=os.path.getmtime)
    dst=os.path.join(EXP,"runs",exp_id,"checkpoints",f"step_{step:08d}")
    os.makedirs(os.path.dirname(dst),exist_ok=True)
    if os.path.exists(dst): shutil.rmtree(dst)
    tmp=dst+".tmp"
    if os.path.exists(tmp): shutil.rmtree(tmp)
    shutil.copytree(src,tmp); os.rename(tmp,dst)
    state.setdefault("snapshots",[]).append(key)
def main():
    os.makedirs(os.path.join(EXP,"data"),exist_ok=True)
    state=json.load(open(STATE)) if os.path.exists(STATE) else {}
    live=os.path.join(EXP,"data/live_status.csv"); new=not os.path.exists(live)
    f=open(live,"a",newline=""); w=csv.writer(f)
    if new: w.writerow(["time","exp_id","algo","task","target_steps","steps","evals","last_eval_step","last_eval_return","elapsed_s","rate_fps","process"])
    sysf=open(os.path.join(EXP,"data/system_monitor.csv"),"a",newline=""); sw=csv.writer(sysf)
    if not os.path.exists(os.path.join(EXP,"data/system_monitor.csv")) or os.path.getsize(os.path.join(EXP,"data/system_monitor.csv"))==0: sw.writerow(["time","gpu_util","gpu_mem_mb","cgroup_cores","mem_gb"])
    last_cpu=None; last_t=None
    while True:
        tstr=now(); manifest=read_manifest(); lines=[]
        lines.append("# All-LAG Campaign Progress (2026-12-17)\n")
        lines.append(f"- Updated: {tstr} CST | STOP_TS: 2026-12-17 23:05:00 CST")
        lines.append("| exp_id | algo | task | steps | target | evals | last_eval | rate_fps | elapsed | state |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        for row in manifest:
            exp=row["exp_id"]; algo=row["algo"]; target=int(row["target_steps"])
            EV=profile_events(exp); steps,nev,elapsed=steps_from_profile(algo,EV)
            prog,pfile=latest_progress(exp)
            if prog:
                steps=max(steps, prog[-1][0]-(10000 if algo=="hasac" else 0))
            # snapshots on new progress points
            prev=state.get("eval_count",{}).get(exp,0)
            if len(prog)>prev:
                time.sleep(0.5)
                for st,rv in prog[prev:]:
                    al=st-(10000 if algo=="hasac" else 0)
                    snapshot(exp,al,state)
                state.setdefault("eval_count",{})[exp]=len(prog)
                json.dump(state,open(STATE,"w"),indent=1)
            last=prog[-1] if prog else None
            st=proc_state(exp)
            rate=(steps/elapsed if steps and elapsed else None)
            w.writerow([tstr,exp,algo,row["task"],target,steps,len(prog),last[0] if last else "",last[1] if last else "",elapsed,None if rate is None else round(rate,1),st])
            lines.append(f"| {exp} | {algo} | {row['task']} | {steps:,} | {target:,} | {len(prog)} | {('%.3f'%last[1]) if last else '—'} | {('%.1f'%rate) if rate else '—'} | {('%.2fh'%(elapsed/3600)) if elapsed else '—'} | {st} |")
        f.flush()
        # system
        try:
            g=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True).strip().splitlines()
            gpus=";".join(x.replace(", ","/") for x in g)
        except Exception: gpus="?"
        try:
            txt=open("/sys/fs/cgroup/cpu.stat").read(); usage=int(re.search(r"usage_usec\s+(\d+)",txt).group(1))/1e6; t=time.time()
            cores=(usage-last_cpu)/(t-last_t) if last_cpu is not None else None; last_cpu=usage; last_t=t
        except Exception: cores=None
        mem=int(open("/sys/fs/cgroup/memory.current").read())/2**30 if os.path.exists("/sys/fs/cgroup/memory.current") else None
        sw.writerow([tstr,gpus,None if cores is None else round(cores,2),None if mem is None else round(mem,2)]); sysf.flush()
        lines.append(f"\n- System: GPUs util/mem={gpus}; cgroup cores={cores if cores is None else round(cores,2)}/48; mem={round(mem,2) if mem else '?'} GiB")
        # error scan
        lines.append("\n## Errors")
        for row in manifest:
            exp=row["exp_id"]; p=os.path.join(EXP,"runs",exp,"stdout.log")
            if not os.path.exists(p): lines.append(f"- {exp}: no stdout yet"); continue
            try:
                sz=os.path.getsize(p); data=open(p,"rb").read()[-100000:].decode(errors="ignore")
                hits=re.findall(r"Traceback|RuntimeError|CUDA out of memory|NaN",data)
                lines.append(f"- {exp}: hits={len(hits)}"+("; "+data.splitlines()[-1][:120] if hits else ""))
            except Exception as e: lines.append(f"- {exp}: scan err {e}")
        lines.append("\n## Notes\n- Training auto-stops at 23:05; each run exits at its official num_env_steps.")
        tmp=os.path.join(EXP,"progress.md.tmp"); open(tmp,"w").write("\n".join(lines)+"\n"); os.replace(tmp,os.path.join(EXP,"progress.md"))
        time.sleep(TICK)
if __name__=="__main__": main()
