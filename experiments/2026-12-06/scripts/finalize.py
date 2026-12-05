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
    "eval_team_split.py",
    "make_experiment_manifest.py",
    "make_paper_validation_manifest.py",
    "final_answers.py",
    "make_figures.py",
    "archive_artifacts.py",
]


def main():
    for step in STEPS:
        path = os.path.join(EXP, "scripts", step)
        print(f"=== {step} ===", flush=True)
        r = subprocess.run([PY, path], cwd=ROOT, text=True, capture_output=True)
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
