#!/usr/bin/env python3
"""Generate figures for 2026-12-17 all-LAG campaign from real progress/profile data."""
import csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

EXP="/root/autodl-tmp/our-HARL/experiments/2026-12-17_lag_all"
OLD="/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
LAGREPO="/root/autodl-tmp/LightAircraftGame"
FIG=os.path.join(EXP,"figures"); os.makedirs(FIG,exist_ok=True)
COLORS={"mappo":"#2ca02c","happo":"#1f77b4","hasac":"#9467bd","haa2c":"#ff7f0e"}
LABELS={"mappo":"MAPPO","happo":"HAPPO","hasac":"HASAC","haa2c":"HAA2C"}
TASKS10=["2v2/NoWeapon/HierarchySelfplay","2v2/NoWeapon/Selfplay","2v2/NoWeapon/vsBaseline",
         "2v2/ShootMissile/HierarchySelfplay","2v2/ShootMissile/HierarchyVsBaseline"]
SHORT={"2v2/NoWeapon/HierarchySelfplay":"NoWeapon HierarchySelfplay","2v2/NoWeapon/Selfplay":"NoWeapon Selfplay",
       "2v2/NoWeapon/vsBaseline":"NoWeapon vsBaseline","2v2/ShootMissile/HierarchySelfplay":"ShootMissile HierarchySelfplay",
       "2v2/ShootMissile/HierarchyVsBaseline":"ShootMissile HierarchyVsBaseline"}
def setup():
    plt.rcParams.update({"font.size":10,"axes.grid":True,"grid.alpha":0.25,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"figure.dpi":300})
def save(fig,name):
    fig.savefig(os.path.join(FIG,name+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(os.path.join(FIG,name+".pdf"),dpi=300,bbox_inches="tight")
    plt.close(fig)
def read_prog(path,hasac=False):
    rows=[]
    if not path or not os.path.exists(path): return rows
    for line in open(path):
        a=line.strip().split(",")
        if len(a)>=2:
            try:
                st=int(float(a[0]))-(10000 if hasac else 0); rw=float(a[1]); rows.append((st,rw))
            except: pass
    return rows
def find_prog(root):
    ps=glob.glob(os.path.join(root,"results","lag","**","progress.txt"),recursive=True)
    return max(ps,key=os.path.getmtime) if ps else None
def smooth(x,y,sigma=500000):
    x=np.asarray(x,float); y=np.asarray(y,float); out=np.zeros_like(y)
    for i in range(len(x)):
        w=np.exp(-0.5*((x-x[i])/sigma)**2); out[i]=(w*y).sum()/w.sum()
    return out
def plot_iclr():
    fig,ax=plt.subplots(figsize=(6.6,4.6))
    # old MAPPO completed
    oldp=glob.glob(os.path.join(OLD,"logs/mappo/lag/**/progress.txt"),recursive=True)
    curves=[]
    if oldp:
        app=read_prog(oldp[0]); curves.append(("mappo",app,"MAPPO (10M complete)"))
    for algo,label in [("happo","HAPPO"),("hasac","HASAC")]:
        exp=f"iclr_{algo}_s1_10m"; p=find_prog(os.path.join(EXP,"runs",exp))
        app=read_prog(p,hasac=(algo=="hasac"))
        if app:
            if algo=="hasac":
                lab=f"{label} (new partial run, {app[-1][0]/1e6:.2f}M/10M, stopped 23:05)"
            else:
                lab=f"{label} (new run, {app[-1][0]/1e6:.2f}M, completed)"
            curves.append((algo,app,lab))
    for algo,app,lab in curves:
        xs=np.array([x for x,_ in app])/1e6; ys=np.array([y for _,y in app])
        sm=smooth(xs*1e6,ys,500000)
        ax.plot(xs,sm,color=COLORS[algo],lw=2.2,label=lab)
        ax.plot(xs,ys,color=COLORS[algo],lw=0.5,alpha=0.25)
        ax.scatter(xs,ys,s=9,color=COLORS[algo],alpha=0.45)
    ax.set_xlabel("Environment Steps (M)"); ax.set_ylabel("Evaluation Episode Return")
    ax.set_title("ICLR 2024 Fig.10(c): LAG Cooperative Non-weapon (2 agents), seed=1")
    ax.xaxis.set_major_locator(MultipleLocator(2)); ax.set_xlim(left=0)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.18),ncol=2,frameon=False,fontsize=8)
    ax.text(0.01,0.02,"seed=1; single deterministic eval trajectory per point\nGaussian smoothing sigma=0.5M steps",transform=ax.transAxes,ha="left",va="bottom",fontsize=7.5,color="#444")
    save(fig,"iclr_fig10c_reproduction")
    # old stopped HASAC attempt plot
    oldh=glob.glob(os.path.join(OLD,"logs/hasac/lag/**/progress.txt"),recursive=True)
    if oldh:
        app=read_prog(oldh[0],hasac=True)
        fig,ax=plt.subplots(figsize=(6.6,4.2))
        xs=np.array([x for x,_ in app])/1e6; ys=np.array([y for _,y in app])
        ax.plot(xs,smooth(xs*1e6,ys,500000),color=COLORS["hasac"],lw=2,label=f"old HASAC attempt stopped at {xs[-1]:.2f}M")
        ax.scatter(xs,ys,s=12,color=COLORS["hasac"],alpha=0.5)
        ax.set_xlabel("Environment Steps (M)"); ax.set_ylabel("Evaluation Episode Return"); ax.legend(frameon=False)
        ax.set_title("Archived old HASAC seed1 partial run (before container restart, non-lossless stop)")
        save(fig,"iclr_old_hasac_partial")
def paper_prog(algo,task):
    # locate official repo progress; TASKS10 entries are like 2v2/NoWeapon/... while
    # LightAircraftGame results are stored under MultipleCombat-2v2/NoWeapon/...
    rel=task[len("2v2/"):] if task.startswith("2v2/") else task
    pat=os.path.join(LAGREPO,"results","lag","MultipleCombat-2v2",rel,algo,"run_formal","seed-*","progress.txt")
    ps=sorted(glob.glob(pat)); return read_prog(ps[0],hasac=(algo=="hasac")) if ps else []
def plot_lag10(algo):
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.4)); axes=axes.flatten()
    for i,task in enumerate(TASKS10):
        ax=axes[i]
        exp=f"lag10_{algo}_{ {'2v2/NoWeapon/HierarchySelfplay':'nw_hself','2v2/NoWeapon/Selfplay':'nw_self','2v2/NoWeapon/vsBaseline':'nw_vsbase','2v2/ShootMissile/HierarchySelfplay':'sm_hself','2v2/ShootMissile/HierarchyVsBaseline':'sm_hvsbase'}[task] }"
        p=find_prog(os.path.join(EXP,"runs",exp)); ours=read_prog(p,hasac=(algo=="hasac"))
        paper=paper_prog(algo,task)
        if ours:
            xs=np.array([x for x,_ in ours])/1e6; ys=np.array([y for _,y in ours])
            ax.plot(xs,ys,color=COLORS[algo],lw=1.6,marker="o",ms=2.5,label=f"ours (seed1, {xs[-1]:.2f}M)")
        if paper:
            xp=np.array([x for x,_ in paper])/1e6; yp=np.array([y for _,y in paper])
            ax.plot(xp,yp,color="gray",ls="--",lw=1.3,marker="x",ms=3,label="paper-reported")
        ax.set_title(SHORT[task],fontsize=10)
        ax.set_xlabel("Env Steps (M)"); ax.set_ylabel("Eval Return"); ax.legend(fontsize=7,frameon=False)
    # last panel summary final values
    ax=axes[5]
    tasks_short=[]; ours_last=[]; paper_last=[]
    for task in TASKS10:
        tag={'2v2/NoWeapon/HierarchySelfplay':'nw_hself','2v2/NoWeapon/Selfplay':'nw_self','2v2/NoWeapon/vsBaseline':'nw_vsbase','2v2/ShootMissile/HierarchySelfplay':'sm_hself','2v2/ShootMissile/HierarchyVsBaseline':'sm_hvsbase'}[task]
        exp=f"lag10_{algo}_{tag}"; ours=read_prog(find_prog(os.path.join(EXP,"runs",exp)),hasac=(algo=="hasac")); paper=paper_prog(algo,task)
        tasks_short.append(tag); ours_last.append(ours[-1][1] if ours else np.nan); paper_last.append(paper[-1][1] if paper else np.nan)
    x=np.arange(len(TASKS10)); ax.bar(x-0.18,ours_last,0.36,color=COLORS[algo],label="ours last")
    ax.bar(x+0.18,paper_last,0.36,color="gray",alpha=0.6,label="paper last")
    ax.set_xticks(x); ax.set_xticklabels(tasks_short,rotation=35,ha="right",fontsize=7)
    ax.set_title("Last-available eval comparison"); ax.legend(fontsize=7,frameon=False)
    fig.suptitle(f"Official LAG Table-1 tasks — {LABELS[algo]} (fresh seed1 run vs paper-reported)",fontsize=12)
    if algo=="happo":
        fig.text(0.5,0.005,"Note: HAPPO uses act.py MultiDiscrete entropy-broadcast fix; official entropy_coef=0.01, not identical to paper's original buggy-entropy run.",ha="center",va="bottom",fontsize=8,color="#444")
    fig.tight_layout(rect=[0,0.025,1,0.96] if algo=="happo" else [0,0,1,0.96]); save(fig,f"lag10_{algo}_curves")
def plot_cost():
    cp=os.path.join(EXP,"data","cost_predictions_all_lag.csv")
    if not os.path.exists(cp): print("no cost predictions yet"); return
    rows=list(csv.DictReader(open(cp)))
    if not rows: return
    tasks=sorted(set(r["task_path"] for r in rows)); algos=["mappo","happo","haa2c","hasac"]
    mat=np.full((len(tasks),len(algos)),np.nan)
    for i,t in enumerate(tasks):
        for j,a in enumerate(algos):
            for r in rows:
                if r["task_path"]==t and r["algo"]==a:
                    mat[i,j]=float(r["pure_hours_per_1M"])
    fig,ax=plt.subplots(figsize=(8.2,9))
    im=ax.imshow(mat,aspect="auto",cmap="viridis")
    ax.set_xticks(range(len(algos))); ax.set_xticklabels([LABELS[a] for a in algos])
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels(tasks,fontsize=7)
    for i in range(len(tasks)):
        for j in range(len(algos)):
            if not np.isnan(mat[i,j]): ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if mat[i,j]>np.nanmedian(mat) else "black")
    ax.set_title("Predicted pure training time per 1M env steps (hours) — 1 GPU / 16 CPU cores\n9 supported LAG tasks x 4 algorithms (36 probes)")
    fig.colorbar(im,ax=ax,label="hours / 1M steps")
    save(fig,"cost_prediction_heatmap")
    # budget comparison official budgets
    fig,ax=plt.subplots(figsize=(8,6))
    for j,a in enumerate(algos):
        vals=[]
        for t in tasks:
            for r in rows:
                if r["task_path"]==t and r["algo"]==a:
                    vals.append(float(r["pure_hours_1.5M"]))
        if vals: ax.scatter([j]*len(vals),vals,label=LABELS[a],color=COLORS[a],alpha=0.7)
    ax.set_xticks(range(len(algos))); ax.set_xticklabels([LABELS[a] for a in algos])
    ax.set_ylabel("Pure training hours for 1.5M env steps (1 GPU/16 cores)"); ax.set_title("Predicted cost across 36 supported configs (9 of 18 task configs x 4 algorithms)")
    ax.legend(frameon=False); save(fig,"cost_prediction_1p5M")
def plot_training_wall():
    p=os.path.join(EXP,"data","training_cost_summary.csv")
    if not os.path.exists(p): return
    rows=[r for r in csv.DictReader(open(p)) if r["group"]=="official_lag10"]
    if not rows: return
    fig,ax=plt.subplots(figsize=(9,4.5))
    ids=[r["exp_id"].replace("lag10_","") for r in rows]
    walls=[float(r["wall_hours_observed"]) if r["wall_hours_observed"] else np.nan for r in rows]
    cols=[COLORS["happo"] if "happo" in r["algo"] else COLORS["hasac"] for r in rows]
    ax.bar(range(len(rows)),walls,color=cols)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(ids,rotation=35,ha="right",fontsize=8)
    ax.set_ylabel("Observed wall time (h, concurrent campaign: up to 9 lanes = 2 ICLR + 7 LAG)"); ax.set_title("Official LAG-10 seed1 runs: observed wall time")
    for i,w in enumerate(walls):
        if not np.isnan(w): ax.text(i,w,f"{w:.2f}",ha="center",va="bottom",fontsize=7)
    save(fig,"official_lag10_walltime")
def main():
    setup(); plot_iclr(); plot_lag10("happo"); plot_lag10("hasac"); plot_cost(); plot_training_wall(); print("figures done")
if __name__=="__main__": main()
