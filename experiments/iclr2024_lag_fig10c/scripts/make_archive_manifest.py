#!/usr/bin/env python3
"""Generate ARCHIVE_MANIFEST.csv for the ICLR 2024 Fig.10(c) campaign.

Artifacts stay at their original persistent paths under
experiments/iclr2024_lag_fig10c (on /root/autodl-tmp, non-volatile).
Checkpoints are listed as kept_on_server (not copied into Git).
"""
import csv
import glob
import hashlib
import os

EXP = "/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c"
OUT = os.path.join(EXP, "artifacts", "ARCHIVE_MANIFEST.csv")


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def add(rows, exp, atype, p, status="in_place"):
    if not os.path.isfile(p):
        rows.append([exp, atype, p, p, 0, "", "missing"])
        return
    rows.append([exp, atype, p, p, os.path.getsize(p), sha16(p), status])


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    # docs/configs/scripts/data/figures at campaign root
    for pat, atype in [
        (os.path.join(EXP, "*.md"), "doc"),
        (os.path.join(EXP, "commands.sh"), "doc"),
        (os.path.join(EXP, "configs", "*.json"), "config"),
        (os.path.join(EXP, "scripts", "*.py"), "script"),
        (os.path.join(EXP, "scripts", "*.sh"), "script"),
        (os.path.join(EXP, "data", "*.csv"), "data"),
        (os.path.join(EXP, "figures", "*"), "figure"),
        (os.path.join(EXP, "reference", "hasac.txt"), "reference"),
    ]:
        for p in sorted(glob.glob(pat)):
            add(rows, "campaign", atype, p)
    # per-algo logs (required artifacts)
    for algo in ["mappo", "happo", "hasac"]:
        exp = f"{algo}_seed1"
        for rel, atype in [("launch.log", "log"), ("exit_code", "log"),
                           ("profile.jsonl", "log"), ("stdout.log", "log"),
                           ("throughput_" + algo + ".csv", "data")]:
            p = os.path.join(EXP, "logs", algo, rel)
            add(rows, exp, atype, p)
        runpat = os.path.join(EXP, "logs", algo, "lag", "MultipleCombat-2v2",
                              "NoWeapon", "vsBaseline", algo, f"{algo}_seed1", "seed-*")
        for run in sorted(glob.glob(runpat)):
            for name, atype in [("progress.txt", "log"), ("config.json", "config")]:
                add(rows, exp, atype, os.path.join(run, name))
            # keep a short stdout tail copy if present
            tail_src = os.path.join(EXP, "logs", algo, "stdout.log")
            tail_dst = os.path.join(run, "stdout_tail.txt")
            if os.path.exists(tail_src) and not os.path.exists(tail_dst):
                with open(tail_src, "rb") as f:
                    f.seek(max(0, os.path.getsize(tail_src) - 65536))
                    data = f.read()
                with open(tail_dst, "wb") as f:
                    f.write(data)
            add(rows, exp, "log_tail", tail_dst)
        # checkpoint snapshots
        for ck in sorted(glob.glob(os.path.join(EXP, "checkpoints", algo, "step_*"))):
            if not os.path.isdir(ck):
                continue
            for p in sorted(glob.glob(os.path.join(ck, "*"))):
                if os.path.isfile(p):
                    add(rows, exp, "checkpoint", p, status="kept_on_server")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "artifact_type", "original_path", "archive_path",
                    "bytes", "sha256_16", "status"])
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
