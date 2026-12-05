#!/usr/bin/env python3
"""Sample system/GPU utilisation during the campaign into CSV."""
import os
import subprocess
import time

OUT = "/root/autodl-tmp/our-HARL/experiments/2026-12-06/analysis/system_monitor.csv"
INTERVAL = 15

FIELDS = [
    "ts",
    "iso",
    "load1",
    "cgroup_cpu_usage_usec",
    "cgroup_cpu_nr_throttled",
    "mem_current_gb",
    "gpu0_util",
    "gpu0_mem_mb",
    "gpu0_power_w",
    "gpu1_util",
    "gpu1_mem_mb",
    "gpu1_power_w",
    "gpu2_util",
    "gpu2_mem_mb",
    "gpu2_power_w",
    "train_proc_count",
    "train_cpu_pct_sum",
    "train_rss_gb_sum",
]


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    f = open(OUT, "a", buffering=1)
    if new:
        f.write(",".join(FIELDS) + "\n")
    while True:
        ts = time.time()
        gpus = {0: ("0", "0", "0"), 1: ("0", "0", "0"), 2: ("0", "0", "0")}
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            for line in out.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) >= 4 and p[0].isdigit():
                    gpus[int(p[0])] = (p[1], p[2], p[3])
        except Exception:
            pass

        # training processes: setproctitle gives e.g. happo-lag-<exp>
        proc_count = 0
        cpu_sum = 0.0
        rss_sum = 0.0
        try:
            ps = subprocess.check_output(
                ["ps", "-eo", "pcpu,rss,comm"], text=True, timeout=10
            )
            for line in ps.splitlines()[1:]:
                parts = line.split(None, 2)
                if len(parts) < 3:
                    continue
                comm = parts[2]
                if comm.startswith(("happo-lag-", "hasac-lag-", "hatrpo-lag-")):
                    proc_count += 1
                    cpu_sum += float(parts[0])
                    rss_sum += float(parts[1]) / 1024 / 1024
        except Exception:
            pass

        mem_current = read("/sys/fs/cgroup/memory.current", "0")
        cpu_stat = read("/sys/fs/cgroup/cpu.stat", "")
        usage = "0"
        throttled = "0"
        for line in cpu_stat.splitlines():
            if line.startswith("usage_usec"):
                usage = line.split()[1]
            elif line.startswith("nr_throttled"):
                throttled = line.split()[1]

        row = [
            f"{ts:.3f}",
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
            read("/proc/loadavg", " ").split()[0],
            usage,
            throttled,
            f"{int(mem_current or 0) / 1024**3:.2f}",
        ]
        for i in range(3):
            row += list(gpus[i])
        row += [str(proc_count), f"{cpu_sum:.1f}", f"{rss_sum:.2f}"]
        f.write(",".join(row) + "\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
