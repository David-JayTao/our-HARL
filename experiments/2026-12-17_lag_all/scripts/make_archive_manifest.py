#!/usr/bin/env python3
"""生成 2026-12-17 All-LAG + ICLR 旧 campaign 的逐文件归档清单.

输出: experiments/2026-12-17_lag_all/manifests/ARCHIVE_MANIFEST.csv
列: experiment, artifact_type, original_path, archive_path, bytes, sha256_16, status
- in_place: 轻量文档/配置/脚本/数据/图/清单，已提交 Git。
- kept_on_server: 大体积原始 run 日志、checkpoint、probe 日志与论文 reference，
  保留在服务器磁盘，不提交 Git；清单记录路径、大小与 SHA256 前 16 位。
本脚本不使用 mv/rm，仅读取文件并写清单本身。
"""
import csv
import hashlib
import os

REPO = "/root/autodl-tmp/our-HARL"
NEW_NAME = "2026-12-17_lag_all"
OLD_NAME = "iclr2024_lag_fig10c"
NEW = os.path.join(REPO, "experiments", NEW_NAME)
OLD = os.path.join(REPO, "experiments", OLD_NAME)
OUT = os.path.join(NEW, "manifests", "ARCHIVE_MANIFEST.csv")


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def classify(rel, in_place):
    parts = rel.split("/")
    base = parts[-1]
    if "checkpoints" in parts or "models" in parts:
        return "checkpoint"
    if "reference" in parts:
        return "reference"
    if "configs" in parts or base == "config.json":
        return "config"
    if "scripts" in parts or base.endswith(".sh"):
        return "script"
    if "figures" in parts:
        return "figure"
    if "data" in parts:
        return "data"
    if "manifests" in parts:
        return "manifest"
    if "runs_cost" in parts:
        return "probe_log"
    if in_place and base.endswith(".md"):
        return "doc"
    if in_place and base == "commands.sh":
        return "doc"
    if "logs" in parts or base.endswith((".log", ".jsonl", ".txt")):
        return "log"
    if base == "exit_code":
        return "log"
    return "artifact"


def add_file(rows, exp_name, path, in_place):
    rel = os.path.relpath(path, REPO)
    rows.append({
        "experiment": exp_name,
        "artifact_type": classify(rel, in_place),
        "original_path": rel,
        "archive_path": rel,
        "bytes": os.path.getsize(path),
        "sha256_16": sha16(path),
        "status": "in_place" if in_place else "kept_on_server",
    })


def walk_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            # TensorBoard event filenames embed the container hostname and have no
            # long-term archival value; exclude from Git-visible manifest.
            if name.startswith("events.out.tfevents."):
                continue
            p = os.path.join(dirpath, name)
            if os.path.abspath(p) == os.path.abspath(OUT):
                continue
            if os.path.isfile(p):
                yield p


def is_in_place_new(rel):
    # rel is relative to experiments/2026-12-17_lag_all
    top = rel.split("/")[0]
    if top in ("runs", "runs_cost"):
        return False
    if rel.startswith("manifests/"):
        name = os.path.basename(rel)
        return name.endswith(".csv") or name.endswith(".json")
    return True


def is_in_place_old(rel):
    # rel is relative to experiments/iclr2024_lag_fig10c
    top = rel.split("/")[0]
    if top in ("logs", "checkpoints", "reference"):
        return False
    return True


def main():
    rows = []
    for p in walk_files(NEW):
        rel = os.path.relpath(p, NEW)
        if rel.startswith("manifests/") and (rel.endswith(".pid") or rel == "manifests/monitor_state.json"):
            continue
        add_file(rows, NEW_NAME, p, is_in_place_new(rel))
    for p in walk_files(OLD):
        rel = os.path.relpath(p, OLD)
        add_file(rows, OLD_NAME, p, is_in_place_old(rel))
    rows.sort(key=lambda r: (r["experiment"], r["original_path"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cols = ["experiment", "artifact_type", "original_path", "archive_path",
            "bytes", "sha256_16", "status"]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"wrote {OUT}: {len(rows)} rows")
    print("status:", Counter(r["status"] for r in rows))
    print("experiment:", Counter(r["experiment"] for r in rows))
    print("in_place_missing_on_disk: n/a; total in_place bytes:",
          sum(r["bytes"] for r in rows if r["status"] == "in_place"))


if __name__ == "__main__":
    main()
