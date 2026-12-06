#!/usr/bin/env python3
"""Archive small, high-value artifacts from each run into git-tracked dirs.

Copies only metrics/config/logs (small). Model checkpoints stay on the server;
their paths and sizes are recorded in the manifest instead of copying.
"""
import csv
import glob
import hashlib
import os
import shutil

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
ARCH = os.path.join(EXP, "artifacts")


def latest_run_dir(exp_id):
    pats = glob.glob(os.path.join(EXP, "runs", exp_id, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
    return max(pats, key=os.path.getmtime) if pats else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_artifact(rows, exp_id, kind, src, dst_rel):
    if not os.path.exists(src):
        rows.append([exp_id, kind, os.path.relpath(src, ROOT), "", "", "missing"])
        return
    dst = os.path.join(ARCH, exp_id, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    rows.append([
        exp_id, kind, os.path.relpath(src, ROOT), os.path.relpath(dst, ROOT),
        os.path.getsize(dst), sha256(dst)[:16], "copied",
    ])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+",
                    default=[os.path.join(EXP, "manifests/experiments.csv")])
    args = ap.parse_args()
    manifest = []
    for mpath in args.manifests:
        for r in csv.DictReader(open(mpath)):
            manifest.append(r["exp_id"])
    rows = []
    for exp_id in manifest:
        run = latest_run_dir(exp_id)
        run_root = os.path.join(EXP, "runs", exp_id)
        if not run:
            rows.append([exp_id, "run", "", "", "", "", "missing"])
            continue
        copy_artifact(rows, exp_id, "progress", os.path.join(run, "progress.txt"), "progress.txt")
        copy_artifact(rows, exp_id, "config", os.path.join(run, "config.json"), "config.json")
        copy_artifact(rows, exp_id, "summary", os.path.join(run, "logs", "summary.json"), "summary.json")
        copy_artifact(rows, exp_id, "profile", os.path.join(run_root, "profile.jsonl"), "profile.jsonl")
        copy_artifact(rows, exp_id, "launch", os.path.join(run_root, "launch.log"), "launch.log")
        # stdout may be large; copy tail up to 2 MB
        stdout = os.path.join(run_root, "stdout.log")
        if os.path.exists(stdout):
            dst = os.path.join(ARCH, exp_id, "stdout_tail.log")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(stdout, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 2 * 1024 * 1024))
                data = f.read()
            with open(dst, "wb") as f:
                f.write(data)
            rows.append([
                exp_id, "stdout_tail", os.path.relpath(stdout, ROOT), os.path.relpath(dst, ROOT),
                len(data), sha256(dst)[:16], "tail_2MB",
            ])
        # record checkpoints without copying
        for pt in sorted(glob.glob(os.path.join(run, "models", "*.pt"))):
            rows.append([
                exp_id, "checkpoint_not_copied", os.path.relpath(pt, ROOT), "",
                os.path.getsize(pt), sha256(pt)[:16], "kept_on_server",
            ])

    os.makedirs(ARCH, exist_ok=True)
    out = os.path.join(ARCH, "ARCHIVE_MANIFEST.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "artifact_type", "original_path", "archive_path", "bytes", "sha256_16", "status"])
        w.writerows(rows)
    print("wrote", out, "rows", len(rows))


if __name__ == "__main__":
    main()
