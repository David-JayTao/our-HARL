#!/usr/bin/env bash
# ICLR 2024 HASAC Figure 10(c) — reproducible commands
# Campaign START: 2026-12-17 03:31:34 CST; hard deadline 23:31:34 CST; stop training 23:01:34 CST.
set -euo pipefail

ROOT=/root/autodl-tmp/our-HARL
EXP="$ROOT/experiments/iclr2024_lag_fig10c"
cd "$ROOT"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate harl

# 0) Regenerate independent ICLR configs (does not touch experiments/2026-12-06)
# python "$EXP/scripts/make_configs.py"

# 1) Formal runs: MAPPO / HAPPO / HASAC, each 10,000,000 env steps, seed=1.
#    run_train.sh activates env, exports CUDA_VISIBLE_DEVICES=0 and OMP/MKL/OPENBLAS=1,
#    writes launch.log (config SHA256, git SHA, time, args), stdout.log, profile.jsonl.
#    Launch detached so training survives SSH disconnect:
export CUDA_VISIBLE_DEVICES=0
nohup setsid bash "$EXP/scripts/run_train.sh" mappo > "$EXP/logs/mappo/wrapper.log" 2>&1 < /dev/null &
echo $! > "$EXP/logs/mappo/launcher.pid"
nohup setsid bash "$EXP/scripts/run_train.sh" happo > "$EXP/logs/happo/wrapper.log" 2>&1 < /dev/null &
echo $! > "$EXP/logs/happo/launcher.pid"
nohup setsid bash "$EXP/scripts/run_train.sh" hasac > "$EXP/logs/hasac/wrapper.log" 2>&1 < /dev/null &
echo $! > "$EXP/logs/hasac/launcher.pid"
# (Concurrency scheme is decided/recorded in hardware_benchmark.md; if Scheme B/C
#  is used, launch only the selected algorithms per stage and adjust commands here.)

# 2) Monitoring (updates progress.md every 30 s, snapshots models to checkpoints/<algo>/step_*/,
#    writes logs/throughput_<algo>.csv and logs/system_monitor.csv):
nohup setsid python "$EXP/scripts/monitor_training.py" > "$EXP/logs/monitor.log" 2>&1 < /dev/null &
echo $! > "$EXP/logs/monitor.pid"

# 3) Stop training at 23:01:34 CST (send SIGINT/SIGTERM to training pids; keep logs/checkpoints):
#    Use scripts/stop_training.sh (created near deadline) or:
#    for a in mappo happo hasac; do pkill -TERM -f "${a}-lag-${a}_seed1" || true; done
#    Then wait for processes to exit; check logs/<algo>/exit_code and latest checkpoints.

# 4) Export data + generate figures (real logs only; no interpolation/fabrication):
python "$EXP/scripts/plot_results.py"

# 5) Resume / weight-loading (LIMITED — NOT lossless resume):
#    HARL restore() loads ONLY actor/critic/value_normalizer weights. It does NOT
#    restore optimizer state, HASAC replay buffer, alpha optimizer objects, RNG state,
#    iteration/step counter, or LR schedule. Old checkpoints from 2025 tech-report
#    configs (experiments/2026-12-06) are incompatible and must not be used.
#    To evaluate or warm-start a saved snapshot explicitly (new exp_name, never
#    overwrite the original run):
#      python examples/train.py --load_config "$EXP/configs/mappo_seed1.json" \
#        --exp_name mappo_warmstart --log_dir "$EXP/logs/warmstart" \
#        --model_dir "$EXP/checkpoints/mappo/step_010000000"
#    For strict continuation one would additionally need a full-state checkpoint
#    (optimizer/replay buffer/RNG/step); HARL does not provide it in this codebase.
