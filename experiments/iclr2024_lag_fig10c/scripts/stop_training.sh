#!/usr/bin/env bash
# Gracefully stop the three ICLR 2024 Fig.10(c) training runs.
# Uses SIGTERM; last saved HARL eval checkpoint remains in checkpoints/<algo>/step_*.
set -uo pipefail
EXP=/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c
for a in mappo happo hasac; do
  if pgrep -f "${a}-lag-${a}_seed1" >/dev/null 2>&1; then
    echo "[$(date -Is)] sending SIGTERM to ${a} processes"
    pkill -TERM -f "${a}-lag-${a}_seed1" || true
  else
    echo "[$(date -Is)] ${a}: no running process"
  fi
done
for i in $(seq 1 30); do
  alive=0
  for a in mappo happo hasac; do
    pgrep -f "${a}-lag-${a}_seed1" >/dev/null 2>&1 && alive=1
  done
  [ "$alive" -eq 0 ] && break
  python -c "import time; time.sleep(1)"
done
for a in mappo happo hasac; do
  if pgrep -f "${a}-lag-${a}_seed1" >/dev/null 2>&1; then
    echo "[$(date -Is)] ${a} still alive; sending SIGKILL"
    pkill -KILL -f "${a}-lag-${a}_seed1" || true
  fi
  echo "[$(date -Is)] ${a}: exit_code=$(cat "$EXP/logs/$a/exit_code" 2>/dev/null || echo '(none)')"
done
