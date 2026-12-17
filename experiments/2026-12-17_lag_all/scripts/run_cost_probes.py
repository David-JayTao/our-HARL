#!/usr/bin/env python3
"""Run short-segment cost probes for all upstream HARL LAG task configs x algos."""
import argparse, csv, glob, json, os, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT="/root/autodl-tmp/our-HARL"; EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
MAN=os.path.join(EXP,"manifests/cost_probes.csv"); OUT=os.path.join(EXP,"data/cost_probes_results.csv")
FIELDS=["probe_id","algo","scenario","task_path","n_rollout_threads","torch_threads","rc","wall_s","rate_fps",
        "steps_measured","elapsed_measured","rollout_s_mean","compute_s_mean","train_s_mean",
        "action_s_delta","env_s_delta","insert_s_delta","train_s_delta","warmup_s","error_tail"]
def run_one(row,gpu,timeout):
    pid=row["probe_id"]; cfg=os.path.join(EXP,row["config"])
    outdir=os.path.join(EXP,"runs_cost",pid); os.makedirs(outdir,exist_ok=True)
    stdout=os.path.join(outdir,"stdout.log"); prof=os.path.join(outdir,"profile.jsonl")
    for p in [prof,stdout]:
        if os.path.exists(p): os.remove(p)
    env=os.environ.copy(); env.update({"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","HARL_PROFILE_JSONL":prof})
    cmd=[sys.executable,"examples/train.py","--load_config",cfg,"--exp_name",pid,"--log_dir",outdir]
    t0=time.time()
    with open(stdout,"w") as fo:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fo,stderr=subprocess.STDOUT,start_new_session=True)
        try: rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL); rc=-9
    wall=time.time()-t0
    events=[]
    if os.path.exists(prof):
        for line in open(prof):
            try: events.append(json.loads(line))
            except: pass
    algo=row["algo"]; res={**row,"rc":rc,"wall_s":round(wall,2),"rate_fps":"","steps_measured":"","elapsed_measured":"",
        "rollout_s_mean":"","compute_s_mean":"","train_s_mean":"","action_s_delta":"","env_s_delta":"","insert_s_delta":"","train_s_delta":"","warmup_s":"","error_tail":""}
    try:
        if algo=="hasac":
            its=[e for e in events if e.get("event")=="op_interval"]
            w=[e for e in events if e.get("event")=="op_warmup"]
            if w: res["warmup_s"]=round(w[-1].get("seconds",0),2)
            if len(its)>=2:
                a,b=its[-2],its[-1]; ds=b["env_steps"]-a["env_steps"]; dt=b["elapsed_s"]-a["elapsed_s"]
                res["rate_fps"]=round(ds/dt,1) if dt>0 else ""
                res["steps_measured"]=ds; res["elapsed_measured"]=round(dt,2)
                for k in ["action_s","env_s","insert_s","train_s"]:
                    res[k+"_delta"]=round(b.get(k,0)-a.get(k,0),2)
            elif len(its)==1:
                b=its[0]; res["steps_measured"]=b["env_steps"]-10000; res["elapsed_measured"]=round(b["elapsed_s"],2)
                res["rate_fps"]=round((b["env_steps"]-10000)/max(b["elapsed_s"],1e-6),1)
                for k in ["action_s","env_s","insert_s","train_s"]: res[k+"_delta"]=round(b.get(k,0),2)
        else:
            its=[e for e in events if e.get("event")=="ppo_iteration"]
            if len(its)>=2:
                a,b=its[0],its[-1]; ds=b["total_num_steps"]-a["total_num_steps"]; dt=b["elapsed_s"]-a["elapsed_s"]
                res["rate_fps"]=round(ds/dt,1) if dt>0 else ""; res["steps_measured"]=ds; res["elapsed_measured"]=round(dt,2)
                seg=its[1:]
                res["rollout_s_mean"]=round(sum(x["rollout_s"] for x in seg)/len(seg),3)
                res["compute_s_mean"]=round(sum(x["compute_s"] for x in seg)/len(seg),3)
                res["train_s_mean"]=round(sum(x["train_s"] for x in seg)/len(seg),3)
            elif len(its)==1:
                b=its[0]; res["steps_measured"]=b["total_num_steps"]; res["elapsed_measured"]=round(b["elapsed_s"],2)
                res["rate_fps"]=round(b["total_num_steps"]/max(b["elapsed_s"],1e-6),1)
                res["rollout_s_mean"]=round(b["rollout_s"],3); res["compute_s_mean"]=round(b["compute_s"],3); res["train_s_mean"]=round(b["train_s"],3)
    except Exception as e:
        res["error_tail"]=f"parse_err:{e}"
    if rc!=0 and os.path.exists(stdout):
        try: res["error_tail"]=open(stdout,errors="ignore").read()[-500:].replace("\n"," | ")
        except: pass
    return res
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--parallel",type=int,default=4); ap.add_argument("--gpus",default="0,1,2"); ap.add_argument("--timeout",type=int,default=240); ap.add_argument("--only-algo",default=""); ap.add_argument("--task-filter",default="")
    args=ap.parse_args(); gpus=[g.strip() for g in args.gpus.split(",")]
    rows=list(csv.DictReader(open(MAN)))
    if args.only_algo: rows=[r for r in rows if r["algo"] in args.only_algo.split(",")]
    if args.task_filter: rows=[r for r in rows if args.task_filter in r["task_path"]]
    done=set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            if r.get("rc")=="0": done.add(r["probe_id"])
    rows=[r for r in rows if r["probe_id"] not in done]
    print(f"cost probes to run: {len(rows)} parallel={args.parallel} gpus={gpus}",flush=True)
    os.makedirs(os.path.dirname(OUT),exist_ok=True)
    newfile=not os.path.exists(OUT)
    lock=__import__("threading").Lock()
    with open(OUT,"a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if newfile: w.writeheader()
        def task(i,row):
            return run_one(row,gpus[i%len(gpus)],args.timeout)
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs={ex.submit(task,i,row):row for i,row in enumerate(rows)}
            for fut in as_completed(futs):
                res=fut.result()
                with lock:
                    w.writerow({k:res.get(k,"") for k in FIELDS}); f.flush()
                    print(f"{res['probe_id']} rc={res['rc']} rate={res['rate_fps']} wall={res['wall_s']}",flush=True)
if __name__=="__main__": main()
