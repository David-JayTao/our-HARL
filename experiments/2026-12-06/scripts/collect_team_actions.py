#!/usr/bin/env python3
"""Collect one deterministic evaluation episode's high-level actions.

Diagnostic for direction C (team coordination). Reuses HARL's own eval loop by
monkeypatching the eval env's step() to record the actions that the runner
passes to the environment. No training and no change to the runner code.

Usage:
  python collect_team_actions.py --config ... --checkpoint .../models \
      --gpu 2 --out analysis/team_split/happo_nw_hself_actions.npz
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = "/root/autodl-tmp/our-HARL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-name", default="collect_team_actions")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, ROOT)

    cfg = json.load(open(args.config))
    algo_args = cfg["algo_args"]
    env_args = cfg["env_args"]
    algo_args["train"]["model_dir"] = os.path.abspath(args.checkpoint)
    algo_args["train"]["n_rollout_threads"] = 1
    algo_args["train"]["num_env_steps"] = int(
        algo_args["train"]["episode_length"]
    ) * int(algo_args["eval"]["n_eval_rollout_threads"])
    algo_args["eval"]["use_eval"] = True
    algo_args["eval"]["eval_episodes"] = 1
    algo_args["eval"]["n_eval_rollout_threads"] = 1
    algo_args["render"]["use_render"] = False
    algo_args["logger"]["log_dir"] = os.path.join(
        ROOT, "experiments/2026-12-06/runs", args.exp_name
    )

    from harl.runners import RUNNER_REGISTRY

    run_args = {"algo": "happo", "env": "lag", "exp_name": args.exp_name}
    runner = RUNNER_REGISTRY["happo"](run_args, algo_args, env_args)
    runner.prep_rollout()

    acts, rews, dones = [], [], []
    orig_step = runner.eval_envs.step

    def recording_step(actions):
        acts.append(np.asarray(actions).copy())
        obs, share, r, d, infos, avail = orig_step(actions)
        rews.append(np.asarray(r).copy())
        dones.append(np.asarray(d).copy())
        return obs, share, r, d, infos, avail

    runner.eval_envs.step = recording_step
    episodes = 1
    runner.logger.episode_init(episodes)
    runner.eval()
    runner.close()

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out,
        actions=np.concatenate(acts, axis=0),  # (T, num_agents, action_dim)
        rewards=np.concatenate(rews, axis=0),  # (T, num_agents, 1)
        dones=np.concatenate(dones, axis=0),
    )
    print("wrote", out, "steps", sum(a.shape[0] for a in acts))


if __name__ == "__main__":
    main()
