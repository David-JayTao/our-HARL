#!/usr/bin/env python3
"""Launch seed-2 jobs as campaign lanes become free.

Each lane has a campaign job (mostly HASAC, one innovation run) still running.
When it finishes, start the assigned seed-2 job on the same lane/GPU.
"""
import json
import os
import subprocess
import time

ROOT = "/root/autodl-tmp/our-HARL"
EXP = os.path.join(ROOT, "experiments/2026-12-06")
RUN_ONE = os.path.join(EXP, "scripts/run_one.sh")
STATUS = os.path.join(EXP, "manifests/campaign_status.json")
LOG = os.path.join(EXP, "analysis/seed2_wave.log")

# lane -> (campaign exp id it is currently finishing, seed2 exp id, gpu)
LANES = {
    0: ("hasac_sm_hvsbase", "hasac_sm_hvsbase_s2", 0),
    1: ("hasac_sm_hself", "hasac_sm_hself_s2", 1),
    2: ("hasac_nw_hself", "happo_nw_hself_s2", 2),
    3: ("hasac_nw_self", "hasac_nw_self_s2", 0),
    4: ("hasac_nw_vsbase", "happo_nw_vsbase_s2", 1),
    5: ("happo_sm_hvsbase_mix", "happo_nw_self_s2", 2),
}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def lane_free(lane, current_exp):
    if lane == 5:
        # not managed by the campaign scheduler: check its progress directly
        import glob
        pats = glob.glob(os.path.join(EXP, "runs", current_exp, "results", "lag", "*", "*", "*", "*", "*", "seed-*"))
        if not pats:
            return False
        progress = os.path.join(max(pats, key=os.path.getmtime), "progress.txt")
        try:
            last = [l for l in open(progress) if l.strip()][-1]
            return int(float(last.split(",")[0])) >= 1500000
        except (OSError, IndexError, ValueError):
            return False
    try:
        d = json.load(open(STATUS))
        lane_state = d["lanes"][str(lane)]
    except (OSError, KeyError):
        return False
    return lane_state.get("running") is None


def launched(seed2_exp):
    import glob
    return bool(glob.glob(os.path.join(EXP, "runs", seed2_exp, "profile.jsonl")))


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    done = set()
    deadline = time.time() + 6 * 3600
    while len(done) < len(LANES) and time.time() < deadline:
        for lane, (cur, seed2, gpu) in LANES.items():
            if lane in done:
                continue
            if launched(seed2):
                log(f"lane {lane}: {seed2} already launched")
                done.add(lane)
                continue
            if not lane_free(lane, cur):
                continue
            cfg = os.path.join(EXP, f"configs/paper_seed2/{seed2.replace('_s2', '')}.json")
            if not os.path.exists(cfg):
                log(f"lane {lane}: MISSING config {cfg}")
                done.add(lane)
                continue
            cmd = [
                "setsid", "nohup", "timeout", "14400", "bash", RUN_ONE,
                seed2, cfg, str(gpu), "12", "2",
            ]
            with open(os.path.join(EXP, "analysis/seed2_wave_stdout.log"), "a") as f:
                subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=f,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            log(f"lane {lane}: launched {seed2} on gpu {gpu} after {cur}")
            done.add(lane)
        time.sleep(30)
    log(f"wave done: launched {len(done)}/{len(LANES)}")


if __name__ == "__main__":
    main()
