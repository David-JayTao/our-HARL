#!/usr/bin/env python3
"""Generate short-segment cost-probe configs for every upstream HARL LAG task config x supported algos."""
import csv, json, os, sys
ROOT="/root/autodl-tmp/our-HARL"; EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
sys.path.insert(0,ROOT)
from harl.utils.configs_tools import get_defaults_yaml_args
UP=os.path.join(ROOT,"harl/envs/lag/JSBSim/configs")
UPSTREAM=os.path.join("/root/autodl-tmp/HARL","harl/envs/lag/JSBSim/configs")
ALGOS=["mappo","happo","haa2c","hasac"]
# upstream official training configs (exclude test/ eval-only)
paths=[]
for dirpath,_,files in os.walk(UPSTREAM):
    if os.path.sep+"test" in dirpath or dirpath.endswith("/test"): continue
    for fn in sorted(files):
        if fn.endswith(".yaml"):
            rel=os.path.relpath(os.path.join(dirpath,fn),UPSTREAM)[:-5]
            if os.path.exists(os.path.join(UP,rel+".yaml")):
                paths.append(rel)
paths=sorted(paths)
def scenario_of(rel):
    top=rel.split("/")[0]
    return {"1":"SingleControl","1v1":"SingleCombat","2v2":"MultipleCombat"}[top]
out_cfg=os.path.join(EXP,"configs/cost_probe"); os.makedirs(out_cfg,exist_ok=True)
man=[]; catalog=[]
canonical={"1/heading","1v1/NoWeapon/vsBaseline","1v1/DodgeMissile/vsBaseline","1v1/DodgeMissile/HierarchyVsBaseline","2v2/NoWeapon/vsBaseline","2v2/ShootMissile/HierarchyVsBaseline"}
for rel in paths:
    scen=scenario_of(rel); tid=rel.replace("/","__")
    catalog.append({"task_id":tid,"scenario":scen,"task_path":rel,
        "canonical_lag_yaml_option": rel in canonical,
        "config_source":"PKU-MARL/HARL@099d29e harl/envs/lag/JSBSim/configs/"+rel+".yaml"})
    for algo in ALGOS:
        a,e=get_defaults_yaml_args(algo,"lag")
        e.clear(); e.update({"scenario":scen,"task":rel})
        a["seed"]={"seed_specify":True,"seed":1}
        a["device"].update({"cuda":True,"cuda_deterministic":True,"torch_threads":2})
        a["render"]={"use_render":False,"render_episodes":1}
        a["logger"]={"log_dir":"./results"}
        a["eval"].update({"use_eval":False,"n_eval_rollout_threads":1,"eval_episodes":1})
        a["train"]["n_rollout_threads"]=12
        a["train"]["use_linear_lr_decay"]=False
        if algo=="hasac":
            a["train"].update({"num_env_steps":2400,"warmup_steps":10000,"train_interval":50,
                               "update_per_train":1,"eval_interval":100,"log_interval":None})
            # keep default model/algo hyperparameters (HARL default LAG-compatible)
        else:
            a["train"].update({"num_env_steps":6000,"episode_length":100,"eval_interval":10000,
                               "log_interval":10000})
        pid=f"probe_{algo}__{tid}"
        p=os.path.join(out_cfg,pid+".json")
        json.dump({"algo_args":a,"env_args":e,"main_args":{"algo":algo,"env":"lag","exp_name":pid,"load_config":""}},open(p,"w"),indent=2)
        man.append({"probe_id":pid,"algo":algo,"scenario":scen,"task_path":rel,"config":os.path.relpath(p,EXP),
                    "n_rollout_threads":12,"torch_threads":2,"num_env_steps":a["train"]["num_env_steps"]})
with open(os.path.join(EXP,"manifests/lag_task_catalog.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(catalog[0].keys())); w.writeheader(); w.writerows(catalog)
with open(os.path.join(EXP,"manifests/cost_probes.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(man[0].keys())); w.writeheader(); w.writerows(man)
print("tasks",len(paths),"probes",len(man))
