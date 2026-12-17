#!/usr/bin/env python3
"""Collect real training curves, wall-time/cost summary, and predicted cost table."""
import csv, glob, json, os, re, statistics
from datetime import datetime
EXP="/root/autodl-tmp/our-HARL/experiments/2026-12-17_lag_all"
OLD="/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
DATA=os.path.join(EXP,"data"); os.makedirs(DATA,exist_ok=True)
def read_manifest(path):
    with open(path) as f: return list(csv.DictReader(f))
def progress_rows(path):
    rows=[]
    if not path or not os.path.exists(path): return rows
    for line in open(path):
        a=line.strip().split(",")
        if len(a)>=2:
            try: rows.append((int(float(a[0])),float(a[1])))
            except: pass
    return rows
def find_progress(root):
    ps=glob.glob(os.path.join(root,"results","lag","**","progress.txt"),recursive=True)
    if not ps: return None,[]
    p=max(ps,key=os.path.getmtime); return p,progress_rows(p)
def profile(exp_dir):
    p=os.path.join(exp_dir,"profile.jsonl"); evs=[]
    if os.path.exists(p):
        for line in open(p):
            try: evs.append(json.loads(line))
            except: pass
    return evs
def parse_launch(path):
    d={}
    if os.path.exists(path):
        for line in open(path):
            if "=" in line:
                k,v=line.strip().split("=",1); d[k]=v
    return d
def raw_rc(path):
    if not os.path.exists(path): return None
    s=open(path).read().strip()
    return s[3:] if s.startswith("RC=") else s
def to_epoch(s):
    if not s: return None
    try: return datetime.fromisoformat(s).timestamp()
    except: return None
def main():
    manifest=read_manifest(os.path.join(EXP,"manifests/experiments.csv"))
    summary=[]; curves={}
    for row in manifest:
        exp=row["exp_id"]; edir=os.path.join(EXP,"runs",exp); algo=row["algo"]; target=int(row["target_steps"])
        launch=parse_launch(os.path.join(edir,"launch.log"))
        evs=profile(edir); pfile,prog=find_progress(edir)
        key="op_interval" if algo=="hasac" else "ppo_iteration"
        its=[e for e in evs if e.get("event")==key]
        last_steps=0; elapsed=0.0
        if its:
            r=its[-1]
            last_steps=int(r.get("total_num_steps",0) if algo!="hasac" else max(0,int(r.get("env_steps",0))-10000))
            elapsed=float(r.get("elapsed_s",0))
        if prog:
            last_steps=max(last_steps, max(0,prog[-1][0]-(10000 if algo=="hasac" else 0)))
        rc=raw_rc(os.path.join(edir,"exit_code"))
        state="completed" if rc=="0" else ("failed" if rc is not None else ("running_or_stopped_partial"))
        start=to_epoch(launch.get("start")); end=to_epoch(launch.get("end"))
        wall_h=(end-start)/3600 if start and end else (elapsed/3600 if elapsed else None)
        # eval times
        eval_times=[float(e.get("eval_s",0)) for e in its if float(e.get("eval_s",0))>0]
        # steps est for partial HASAC via last interval rate
        est_steps=last_steps
        if algo=="hasac" and len(its)>=2:
            a,b=its[-2],its[-1]; ds=b["env_steps"]-a["env_steps"]; dt=b["elapsed_s"]-a["elapsed_s"]
            if dt>0:
                # only use if process still alive? no; don't extrapolate beyond logged unless running; keep logged steps
                pass
        summary.append({"exp_id":exp,"group":row["group"],"algo":algo,"scenario":row["scenario"],"task":row["task"],
            "seed":row["seed"],"target_steps":target,"last_logged_steps":last_steps,"evals":len(prog),
            "last_eval_step":prog[-1][0] if prog else "","last_eval_return":prog[-1][1] if prog else "",
            "exit_code":rc if rc is not None else "","status":state,
            "start":launch.get("start",""),"end":launch.get("end",""),"wall_hours_observed":None if wall_h is None else round(wall_h,3),
            "profile_elapsed_hours":round(elapsed/3600,3) if elapsed else "",
            "rate_fps_logged":round(last_steps/elapsed,1) if last_steps and elapsed else "",
            "eval_time_mean_s":round(statistics.mean(eval_times),2) if eval_times else "",
            "config":row["config"],"config_sha256":row.get("config_sha256",""),
            "progress_path":pfile or ""})
        curves[exp]={"progress":[(st-(10000 if algo=="hasac" else 0),rw) for st,rw in prog],
                     "profile":evs,"algo":algo,"task":row["task"],"target":target,"status":state}
    # add old completed ICLR MAPPO row and curves
    old_map_edir=os.path.join(OLD,"logs/mappo"); old_mp=glob.glob(os.path.join(OLD,"logs/mappo/lag/**/progress.txt"),recursive=True)
    if old_mp:
        p=old_mp[0]; prog=progress_rows(p); evs=[]
        pp=os.path.join(OLD,"logs/mappo/profile.jsonl")
        if os.path.exists(pp):
            for l in open(pp):
                try: evs.append(json.loads(l))
                except: pass
        its=[e for e in evs if e.get("event")=="ppo_iteration"]
        last_steps=prog[-1][0] if prog else 0; elapsed=its[-1]["elapsed_s"] if its else 0
        evt=[e["eval_s"] for e in its if e.get("eval_s",0)>0]
        summary.append({"exp_id":"iclr_mappo_s1_10m_old","group":"iclr_fig10c","algo":"mappo","scenario":"MultipleCombat",
            "task":"2v2/NoWeapon/vsBaseline","seed":1,"target_steps":10000000,"last_logged_steps":last_steps,"evals":len(prog),
            "last_eval_step":prog[-1][0] if prog else "","last_eval_return":prog[-1][1] if prog else "",
            "exit_code":"0","status":"completed","start":"2026-12-17T04:03:43+08:00","end":"2026-12-17T12:24:26+08:00",
            "wall_hours_observed":8.345,"profile_elapsed_hours":round(elapsed/3600,3) if elapsed else "",
            "rate_fps_logged":round(last_steps/elapsed,1) if last_steps and elapsed else "",
            "eval_time_mean_s":round(statistics.mean(evt),2) if evt else "","config":"iclr2024_lag_fig10c/configs/mappo_seed1.json",
            "config_sha256":"e4cdd13e4811ae67eb88f09da55ea934953ac4590948ed112ed9a7f7a4a570f7","progress_path":p})
        curves["iclr_mappo_s1_10m_old"]={"progress":prog,"profile":evs,"algo":"mappo","task":"2v2/NoWeapon/vsBaseline","target":10000000,"status":"completed"}
    # write training summary
    with open(os.path.join(DATA,"training_cost_summary.csv"),"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    # write all curves long csv
    with open(os.path.join(DATA,"all_curves.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["exp_id","algo","task","step","eval_return"])
        for exp,c in curves.items():
            for st,rw in c["progress"]: w.writerow([exp,c["algo"],c["task"],st,rw])
    # cost probes
    cp=os.path.join(DATA,"cost_probes_results.csv")
    preds=[]
    if os.path.exists(cp):
        probes=list(csv.DictReader(open(cp)))
        for r in probes:
            if r["rc"]!="0" or not r["rate_fps"]: continue
            rate=float(r["rate_fps"])
            row={"probe_id":r["probe_id"],"algo":r["algo"],"scenario":r["scenario"],"task_path":r["task_path"],
                 "n_rollout_threads":r["n_rollout_threads"],"torch_threads":r["torch_threads"],
                 "measured_rate_fps":rate,"pure_hours_per_1M":round(1e6/rate/3600,3),
                 "pure_hours_700k":round(700000/rate/3600,3),"pure_hours_1.5M":round(1500000/rate/3600,3),
                 "pure_hours_2M":round(2000000/rate/3600,3),"pure_hours_10M":round(10000000/rate/3600,3),
                 "probe_wall_s":r["wall_s"],
                 "eval_note":"纯训练时间，不含 eval；eval 开销见完整 run 实测与报告"}
            preds.append(row)
    if preds:
        with open(os.path.join(DATA,"cost_predictions_all_lag.csv"),"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(preds[0].keys())); w.writeheader(); w.writerows(preds)
    print("summary rows",len(summary),"curve exps",len(curves),"cost predictions",len(preds))
if __name__=="__main__": main()
