#!/usr/bin/env python3
"""Build complete HARL configs for ICLR 2024 Fig. 10(c) (LAG Cooperative Non-weapon, 2 agents).

Sources:
- Paper arXiv:2306.10715v6, Table 18 (HASAC) / Table 19 (MAPPO, HAPPO) / Table 4 (common off-policy).
- Official HARL issue #26 author reply (guazimao, 2024-01-16) for MAPPO/HAPPO LAG config.
- HARL official configs for keys not listed in the paper.
"""
import json, os, sys
sys.path.insert(0, "/root/autodl-tmp/our-HARL")
from harl.utils.configs_tools import get_defaults_yaml_args

OUT = "/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c/configs"
os.makedirs(OUT, exist_ok=True)

COMMON_ENV = {"scenario": "MultipleCombat", "task": "2v2/NoWeapon/vsBaseline"}

def base(algo):
    a, e = get_defaults_yaml_args(algo, "lag")
    e.clear(); e.update(COMMON_ENV)
    a["seed"] = {"seed_specify": True, "seed": 1}
    a["device"].update({"cuda": True, "cuda_deterministic": True, "torch_threads": 2})
    a["train"].update({
        "n_rollout_threads": 20,
        "num_env_steps": 10_000_000,
        "use_linear_lr_decay": False,
        "use_proper_time_limits": True,
    })
    a["model"].update({
        "hidden_sizes": [256, 256],
        "activation_func": "relu",
        "use_feature_normalization": True,
        "initialization_method": "orthogonal_",
        "gain": 0.01,
        "lr": 5e-4,
        "critic_lr": 5e-4,
    })
    a["render"] = {"use_render": False, "render_episodes": 10}
    a["logger"] = {"log_dir": "./results"}
    return a, e

configs = {}

# MAPPO: issue #26 + paper Table 19
a, e = base("mappo")
a["train"].update({"episode_length": 1000, "eval_interval": 25, "log_interval": 5, "use_valuenorm": True})
a["eval"].update({"use_eval": True, "n_eval_rollout_threads": 10, "eval_episodes": 20})
a["algo"].update({
    "action_aggregation": "prod", "actor_num_mini_batch": 2, "critic_num_mini_batch": 2,
    "clip_param": 0.05, "critic_epoch": 5, "entropy_coef": 0.0, "fixed_order": True,
    "gae_lambda": 0.95, "gamma": 0.99, "huber_delta": 10.0, "max_grad_norm": 10.0,
    "ppo_epoch": 5, "share_param": True, "use_clipped_value_loss": True, "use_gae": True,
    "use_huber_loss": True, "use_max_grad_norm": True, "use_policy_active_masks": True,
    "value_loss_coef": 1,
})
configs["mappo_seed1"] = {"algo_args": a, "env_args": e,
    "main_args": {"algo": "mappo", "env": "lag", "exp_name": "mappo_seed1", "load_config": ""}}

# HAPPO: issue #26 + paper Table 19
a, e = base("happo")
a["train"].update({"episode_length": 1000, "eval_interval": 25, "log_interval": 5, "use_valuenorm": True})
a["eval"].update({"use_eval": True, "n_eval_rollout_threads": 10, "eval_episodes": 20})
a["algo"].update({
    "action_aggregation": "prod", "actor_num_mini_batch": 2, "critic_num_mini_batch": 2,
    "clip_param": 0.05, "critic_epoch": 5, "entropy_coef": 0.0, "fixed_order": False,
    "gae_lambda": 0.95, "gamma": 0.99, "huber_delta": 10.0, "max_grad_norm": 10.0,
    "ppo_epoch": 5, "share_param": False, "use_clipped_value_loss": True, "use_gae": True,
    "use_huber_loss": True, "use_max_grad_norm": True, "use_policy_active_masks": True,
    "value_loss_coef": 1,
})
configs["happo_seed1"] = {"algo_args": a, "env_args": e,
    "main_args": {"algo": "happo", "env": "lag", "exp_name": "happo_seed1", "load_config": ""}}

# HASAC: paper Table 18 + Table 4; unlisted keys from HARL hasac.yaml
a, e = base("hasac")
a["train"].update({
    "warmup_steps": 10000, "train_interval": 50, "update_per_train": 1,
    "eval_interval": 10000, "use_valuenorm": False,
})
a["eval"].update({"use_eval": True, "n_eval_rollout_threads": 20, "eval_episodes": 40})
a["model"].update({"final_activation_func": "tanh"})
a["algo"].update({
    "auto_alpha": True, "alpha": 0.001, "alpha_lr": 3e-4, "gamma": 0.99,
    "buffer_size": 1_000_000, "batch_size": 1000, "polyak": 0.005, "n_step": 10,
    "use_huber_loss": False, "huber_delta": 10.0, "use_policy_active_masks": True,
    "share_param": False, "fixed_order": False,
})
# policy_freq: paper Table 4 lists 2 (in a mixed HASAC/HATD3 table); HARL hasac.yaml and
# all official HASAC tuned configs omit it -> runner default 1. Recorded in hyperparameter_audit.
configs["hasac_seed1"] = {"algo_args": a, "env_args": e,
    "main_args": {"algo": "hasac", "env": "lag", "exp_name": "hasac_seed1", "load_config": ""}}

for name, cfg in configs.items():
    p = os.path.join(OUT, name + ".json")
    json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
    print("wrote", p)
