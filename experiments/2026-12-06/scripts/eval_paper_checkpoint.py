#!/usr/bin/env python3
"""Evaluate an official paper checkpoint with our (ported) environment.

This is an environment-fidelity test: load the paper authors' saved model
into the same HARL runner used for training, run the paper evaluation
protocol, and compare the resulting reward with the value in their
progress.txt. It produces no training and is not a campaign result.
"""
import argparse
import json
import os
import sys

ROOT = "/root/autodl-tmp/our-HARL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["happo", "hasac"])
    ap.add_argument("--config", required=True, help="paper config json copied into configs/paper")
    ap.add_argument("--checkpoint", required=True, help="paper models/ directory")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--eval-step", type=int, default=1500000)
    ap.add_argument("--exp-name", default="eval_paper_ckpt")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, ROOT)

    cfg = json.load(open(args.config))
    algo_args = cfg["algo_args"]
    env_args = cfg["env_args"]
    algo_args["train"]["model_dir"] = os.path.abspath(args.checkpoint)
    algo_args["eval"]["use_eval"] = True
    algo_args["render"]["use_render"] = False
    # Evaluation only: one training-env worker is enough (actors/critic are
    # restored from the checkpoint). Eval parallelism stays at the paper value.
    algo_args["train"]["n_rollout_threads"] = 1
    algo_args["logger"]["log_dir"] = os.path.join(
        ROOT, "experiments/2026-12-06/runs", args.exp_name
    )

    from harl.runners import RUNNER_REGISTRY

    run_args = {"algo": args.algo, "env": "lag", "exp_name": args.exp_name}
    runner = RUNNER_REGISTRY[args.algo](run_args, algo_args, env_args)

    if args.algo == "happo":
        runner.prep_rollout()
        episodes = (
            int(algo_args["train"]["num_env_steps"])
            // int(algo_args["train"]["episode_length"])
            // int(algo_args["train"]["n_rollout_threads"])
        )
        runner.logger.episode_init(episodes)
        runner.eval()
    else:
        runner.eval(args.eval_step)
    runner.close()


if __name__ == "__main__":
    main()
