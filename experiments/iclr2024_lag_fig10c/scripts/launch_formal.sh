#!/usr/bin/env bash
# Launch formal runs (arguments: algorithm names; default all three = Scheme A),
# plus detached monitor and watchdog. Records exact launch time/args.
set -euo pipefail
ROOT=/root/autodl-tmp/our-HARL
EXP="$ROOT/experiments/iclr2024_lag_fig10c"
cd "$ROOT"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate harl
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
ALGOS=("$@")
if [ ${#ALGOS[@]} -eq 0 ]; then ALGOS=(mappo happo hasac); fi
for a in "${ALGOS[@]}"; do mkdir -p "$EXP/logs/$a" "$EXP/checkpoints/$a"; done
mkdir -p "$EXP/logs" "$EXP/data" "$EXP/figures"
{
  echo "formal_launch_start=$(date -Is)"
  echo "host=$(hostname)"
  echo "git_sha=$(git rev-parse HEAD)"
  echo "algos=${ALGOS[*]}"
  echo "config_shas:"
  for a in "${ALGOS[@]}"; do
    echo "  $a $(sha256sum "$EXP/configs/${a}_seed1.json" | cut -d' ' -f1)"
  done
} | tee -a "$EXP/logs/formal_launch.log"
for a in "${ALGOS[@]}"; do
  nohup setsid bash "$EXP/scripts/run_train.sh" "$a" > "$EXP/logs/$a/wrapper.log" 2>&1 < /dev/null &
  echo $! > "$EXP/logs/$a/launcher.pid"
  echo "launched $a launcher_pid=$! at $(date -Is)" | tee -a "$EXP/logs/formal_launch.log"
done
# detached monitor (progress.md every 30s, snapshots, system/throughput CSV)
if [ ! -f "$EXP/logs/monitor.pid" ] || ! kill -0 "$(cat "$EXP/logs/monitor.pid" 2>/dev/null)" 2>/dev/null; then
  nohup setsid python "$EXP/scripts/monitor_training.py" > "$EXP/logs/monitor.log" 2>&1 < /dev/null &
  echo $! > "$EXP/logs/monitor.pid"
  echo "monitor_pid=$! at $(date -Is)" | tee -a "$EXP/logs/formal_launch.log"
fi
# detached watchdog (auto stop at 23:01:34 CST if still running; final export/plot/archive)
if [ ! -f "$EXP/logs/watchdog.pid" ] || ! kill -0 "$(cat "$EXP/logs/watchdog.pid" 2>/dev/null)" 2>/dev/null; then
  nohup setsid python "$EXP/scripts/watchdog.py" > "$EXP/logs/watchdog_stdout.log" 2>&1 < /dev/null &
  echo $! > "$EXP/logs/watchdog.pid"
  echo "watchdog_pid=$! at $(date -Is)" | tee -a "$EXP/logs/formal_launch.log"
fi
