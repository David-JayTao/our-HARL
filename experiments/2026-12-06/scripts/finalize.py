#!/usr/bin/env python3
"""Run the post-campaign pipeline: collect -> stability -> figures -> archive."""
import os
import subprocess
import sys

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
PY = sys.executable
STEPS = [
    "collect_results.py",
    "analyze_paper_stability.py",
    "analyze_our_stability.py",
    "analyze_costs.py",
    "analyze_ablations.py",
    "eval_team_split.py",
    "make_experiment_manifest.py",
    "make_paper_validation_manifest.py",
    "final_answers.py",
    "make_figures.py",
    "make_figures_extra.py",
    "archive_artifacts.py",
]


def main():
    manifests = os.path.join(EXP, "manifests")
    for step in STEPS:
        path = os.path.join(EXP, "scripts", step)
        print(f"=== {step} ===", flush=True)
        cmd = [PY, path]
        if step in ("collect_results.py", "archive_artifacts.py"):
            cmd += ["--manifests",
                    os.path.join(manifests, "experiments.csv"),
                    os.path.join(manifests, "experiments_seed2.csv"),
                    os.path.join(manifests, "innovation_a.csv")]
        r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        tail = (r.stdout or "").strip().splitlines()[-5:]
        for line in tail:
            print(line)
        if r.returncode != 0:
            print("FAILED", step, "rc", r.returncode)
            print((r.stderr or "")[-2000:])
            return 1
    print("finalize complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
