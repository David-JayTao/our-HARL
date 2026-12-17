#!/usr/bin/env python3
"""Full-training configs for remaining canonical HARL lag.yaml task options (not covered by official LAG paper 10).
Uses HARL default algo params + LAG paper training/eval schedule (HAPPO/MAPPO/HAA2C: 1.5M ep100; HASAC:700K eval interval10000).
No official tuned config exists for these tasks; clearly labeled."""
import csv, json, os, sys
ROOT="/root/autodl-tmp/our-HARL"; EXP=os.path.join(ROOT,"experiments/2026-12-17_lag_all")
sys.path.insert(0,ROOT)
from harl.utils.configs_tools import get_defaults_yaml_args
TASKS=[("SingleControl","1/heading","heading"),
       ("SingleCombat","1v1/NoWeapon/vsBaseline","1v1_nw_vsbase"),
       ("SingleCombat","1v1/DodgeMissile/vsBaseline","1v1_dodge_vsbase"),
       ("SingleCombat","1v1/DodgeMissile/HierarchyVsBaseline","1v1_dodge_hvsbase")]
ALGOS=["mappo","happo","haa2c","hasac"]
out=os.path.join(EXP,"configs/canonical_full"); os.makedirs(out,exist_ok=True)
man=[]
for scen,path,tag in TASKS:
    for algo in ALGOS:
        a,e=get_defaults_yaml_args(algo,"lag")
        e.clear(); e.update({"scenario":scen,"task":path})
        a["seed"]={"seed_specify":True,"seed":1}
        a["device"].update({"cuda":True,"cuda_deterministic":True,"torch_threads":2})
        a["render"]={"use_render":False,"render_episodes":1}
        a["logger"]={"log_dir":"./results"}
        a["train"]["n_rollout_threads"]=12; a["train"]["use_linear_lr_decay"]=False
        if algo=="hasac":
            a["train"].update({"num_env_steps":700000,"warmup_steps":10000,"train_interval":50,"update_per_train":1,"eval_interval":10000,"log_interval":None})
            a["eval"].update({"use_eval":True,"n_eval_rollout_threads":20,"eval_episodes":40})
        else:
            a["train"].update({"num_env_steps":1500000,"episode_length":100,"eval_interval":25,"log_interval":25})
            a["eval"].update({"use_eval":True,"n_eval_rollout_threads":10,"eval_episodes":20})
        exp=f"canon_{algo}_{tag}"; p=os.path.join(out,exp+".json")
        json.dump({"algo_args":a,"env_args":e,"main_args":{"algo":algo,"env":"lag","exp_name":exp,"load_config":""}},open(p,"w"),indent=2)
        man.append({"exp_id":exp,"algo":algo,"scenario":scen,"task":path,"target_steps":a["train"]["num_env_steps"],
                    "threads":12,"seed":1,"config":os.path.relpath(p,EXP),"config_sha256":__import__("hashlib").sha256(open(p,"rb").read()).hexdigest()})
with open(os.path.join(EXP,"manifests/canonical_full.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(man[0].keys())); w.writeheader(); w.writerows(man)
print("canonical full configs",len(man))
