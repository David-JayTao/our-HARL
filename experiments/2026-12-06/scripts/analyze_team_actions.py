#!/usr/bin/env python3
"""Analyze within-team vs cross-team high-level action similarity.

Input: .npz from collect_team_actions.py with
  actions (T, num_agents, 3): [delta_altitude, delta_heading, delta_velocity]
  rewards (T, num_agents, 1)
  dones   (T, num_agents, 1)

For each pair of agents: total-variation distance between their action
marginals (averaged over dimensions) and the fraction of steps with an
identical action tuple. Within-team pairs (0,1) and (2,3) are compared with
the four cross-team pairs.
"""
import argparse
import json
import os

import numpy as np


def tv_distance(p, q):
    return 0.5 * np.abs(p - q).sum()


def marginals(actions, agent, dim, n):
    counts = np.bincount(actions[:, agent, dim], minlength=n).astype(float)
    return counts / max(1.0, counts.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nvec", default="3,5,3",
                    help="comma-separated action cardinalities (length = action dims)")
    args = ap.parse_args()

    d = np.load(args.npz)
    acts = d["actions"]
    rews = d["rewards"]
    T, A, D = acts.shape
    nvec = [int(x) for x in args.nvec.split(",")]
    if len(nvec) != D:
        raise SystemExit(f"--nvec has {len(nvec)} dims but actions have {D}")

    pairs = [(i, j) for i in range(A) for j in range(i + 1, A)]
    within = [(0, 1), (2, 3)]
    rows = []
    for i, j in pairs:
        tvs = []
        cors = []
        for dim in range(D):
            p = marginals(acts, i, dim, nvec[dim])
            q = marginals(acts, j, dim, nvec[dim])
            tvs.append(tv_distance(p, q))
            a = acts[:, i, dim].astype(float)
            b = acts[:, j, dim].astype(float)
            if a.std() > 0 and b.std() > 0:
                cors.append(float(np.corrcoef(a, b)[0, 1]))
            else:
                cors.append(0.0)
        identical = float(np.mean(np.all(acts[:, i, :] == acts[:, j, :], axis=1)))
        rows.append({
            "pair": f"{i}-{j}",
            "kind": "within" if (i, j) in within else "cross",
            "tv_mean": float(np.mean(tvs)),
            "tv_dims": [float(x) for x in tvs],
            "temporal_corr_mean": float(np.mean(cors)),
            "identical_fraction": identical,
        })

    # Team-level reward (agents are already team-averaged by the env per step).
    team_red = rews[:, 0, 0] + rews[:, 1, 0]
    team_blue = rews[:, 2, 0] + rews[:, 3, 0]
    within_tv = [r["tv_mean"] for r in rows if r["kind"] == "within"]
    cross_tv = [r["tv_mean"] for r in rows if r["kind"] == "cross"]
    within_id = [r["identical_fraction"] for r in rows if r["kind"] == "within"]
    cross_id = [r["identical_fraction"] for r in rows if r["kind"] == "cross"]
    within_corr = [r["temporal_corr_mean"] for r in rows if r["kind"] == "within"]
    cross_corr = [r["temporal_corr_mean"] for r in rows if r["kind"] == "cross"]

    summary = {
        "steps": int(T),
        "num_agents": int(A),
        "action_dims": nvec,
        "within_tv_mean": float(np.mean(within_tv)),
        "cross_tv_mean": float(np.mean(cross_tv)),
        "within_identical_mean": float(np.mean(within_id)),
        "cross_identical_mean": float(np.mean(cross_id)),
        "within_temporal_corr_mean": float(np.mean(within_corr)),
        "cross_temporal_corr_mean": float(np.mean(cross_corr)),
        "team_red_return": float(team_red.sum()),
        "team_blue_return": float(team_blue.sum()),
        "pairs": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2, ensure_ascii=False)

    print(f"steps={T} agents={A} dims={nvec}")
    print(f"within-team TV={summary['within_tv_mean']:.3f} "
          f"cross-team TV={summary['cross_tv_mean']:.3f}")
    print(f"within identical={summary['within_identical_mean']:.3f} "
          f"cross identical={summary['cross_identical_mean']:.3f}")
    print(f"within temporal corr={summary['within_temporal_corr_mean']:.3f} "
          f"cross temporal corr={summary['cross_temporal_corr_mean']:.3f}")
    print(f"team returns red={summary['team_red_return']:.2f} blue={summary['team_blue_return']:.2f}")
    for r in rows:
        print(f"  {r['pair']} {r['kind']:6s} TV={r['tv_mean']:.3f} "
              f"corr={r['temporal_corr_mean']:.3f} identical={r['identical_fraction']:.3f} "
              f"dims={['%.2f' % x for x in r['tv_dims']]}")


if __name__ == "__main__":
    main()
