#!/usr/bin/env python3
"""Document the six paper-checkpoint fidelity validations with SHA256 evidence."""
import glob
import hashlib
import json
import os

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
LAG = "/root/autodl-tmp/lag-official/results/lag/MultipleCombat-2v2"
OUT = os.path.join(EXP, "analysis/paper_ckpt_validation")

CASES = [
    {
        "name": "happo_nw_hself",
        "algo": "happo",
        "paper_task": "NoWeapon/HierarchySelfplay",
        "paper_run": "seed-00001-2025-06-16-02-57-00",
        "paper_node": 1500000,
        "config": f"{EXP}/configs/paper/happo_nw_hself.json",
        "eval_exp": "eval_paper_happo_nw_hself",
        "note": "4-agent selfplay; final checkpoint saved at 1.5M eval",
    },
    {
        "name": "happo_nw_self",
        "algo": "happo",
        "paper_task": "NoWeapon/Selfplay",
        "paper_run": "seed-00001-2025-06-16-00-37-43",
        "paper_node": 1500000,
        "config": f"{EXP}/configs/paper/happo_nw_self.json",
        "eval_exp": "eval_paper_happo_nw_self",
        "note": "4-agent non-hierarchical; final checkpoint",
    },
    {
        "name": "happo_nw_vsbase",
        "algo": "happo",
        "paper_task": "NoWeapon/vsBaseline",
        "paper_run": "seed-00001-2025-06-15-22-15-49",
        "paper_node": 1500000,
        "config": f"{EXP}/configs/paper/happo_nw_vsbase.json",
        "eval_exp": "eval_paper_happo_nw_vsbase",
        "note": "2-agent red vs pursue baseline; final checkpoint",
    },
    {
        "name": "happo_sm_hself",
        "algo": "happo",
        "paper_task": "ShootMissile/HierarchySelfplay",
        "paper_run": "seed-00001-2025-06-16-05-50-32",
        "paper_node": 1500000,
        "config": f"{EXP}/configs/paper/happo_sm_hself.json",
        "eval_exp": "eval_paper_happo_sm_hself",
        "note": "4-agent selfplay with missiles; final checkpoint",
    },
    {
        "name": "happo_sm_hvsbase",
        "algo": "happo",
        "paper_task": "ShootMissile/HierarchyVsBaseline",
        "paper_run": "seed-00001-2025-06-15-17-28-30",
        "paper_node": 1500000,
        "config": f"{EXP}/configs/paper/happo_sm_hvsbase.json",
        "eval_exp": "eval_paper_happo_sm_hvsbase",
        "note": "2-agent vs maneuver baseline; final checkpoint",
    },
    {
        "name": "hasac_nw_hself",
        "algo": "hasac",
        "paper_task": "NoWeapon/HierarchySelfplay",
        "paper_run": "seed-00001-2025-06-16-16-13-51",
        "paper_node": 610000,
        "config": f"{EXP}/configs/paper/hasac_nw_hself.json",
        "eval_exp": "eval_paper_hasac_nw_hself",
        "note": "checkpoint saved at the 610K eval (runner saves only inside eval block); "
                "our eval log's step label is 700000 from --eval-step, not checkpoint metadata",
    },
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paper_value(task, run, node):
    p = os.path.join(LAG, task, "happo" if run else "", "run_formal", run, "progress.txt")
    # algo path is filled by caller
    return p


def progress_value(path, node):
    try:
        for line in open(path):
            parts = line.strip().split(",")
            if len(parts) >= 2 and int(float(parts[0])) == node:
                return float(parts[1])
    except OSError:
        pass
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for c in CASES:
        ckpt = os.path.join(LAG, c["paper_task"], c["algo"], "run_formal", c["paper_run"], "models")
        paper_progress = os.path.join(LAG, c["paper_task"], c["algo"], "run_formal", c["paper_run"], "progress.txt")
        eval_dirs = glob.glob(os.path.join(EXP, "runs", c["eval_exp"], "lag", "*", "*", "*", "*", c["eval_exp"], "seed-*"))
        eval_dir = None
        observed = None
        eval_config = None
        # prefer the successful run with non-empty progress
        for d in sorted(eval_dirs, key=os.path.getmtime, reverse=True):
            p = os.path.join(d, "progress.txt")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                eval_dir = d
                observed = progress_value(p, c["paper_node"]) or progress_value(p, 700000) or progress_value(p, 1500000)
                eval_config = os.path.join(d, "config.json")
                break
        files = {}
        for p in sorted(glob.glob(os.path.join(ckpt, "*.pt"))):
            files[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        rows.append({
            "name": c["name"],
            "algo": c["algo"],
            "task": c["paper_task"],
            "paper_run": c["paper_run"],
            "paper_node": c["paper_node"],
            "paper_expected": progress_value(paper_progress, c["paper_node"]),
            "our_observed": observed,
            "abs_diff": abs(observed - progress_value(paper_progress, c["paper_node"]))
            if observed is not None and progress_value(paper_progress, c["paper_node"]) is not None else None,
            "checkpoint_dir": ckpt,
            "checkpoint_files": files,
            "eval_run_dir": os.path.relpath(eval_dir, ROOT) if eval_dir else None,
            "eval_config": eval_config,
            "note": c["note"],
        })
    path = os.path.join(OUT, "MANIFEST.json")
    json.dump(rows, open(path, "w"), indent=2, ensure_ascii=False)
    print("wrote", path)
    for r in rows:
        print(r["name"], "expected", r["paper_expected"], "observed", r["our_observed"], "diff", r["abs_diff"])


if __name__ == "__main__":
    main()
