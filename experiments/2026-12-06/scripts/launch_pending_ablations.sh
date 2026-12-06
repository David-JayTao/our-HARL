#!/bin/bash
# Wait for the seed2 jobs occupying the last two lanes to finish, then use the
# freed lanes for the remaining direction-A ablations. Each ablation is 510K
# HAPPO NoWeapon Selfplay, comparable to a2/a3 already running.
set -u
cd /root/autodl-tmp/our-HARL || exit 1
EXP=experiments/2026-12-06

wait_done() {
  local e=$1
  for _ in $(seq 1 360); do
    if [ -f "$EXP/runs/$e/exit_code" ]; then
      echo "$(date '+%T') $e done: $(cat "$EXP/runs/$e/exit_code")"
      return 0
    fi
    sleep 20
  done
  echo "$(date '+%T') $e wait timeout"
  return 1
}

launch() {
  local e=$1 cfg=$2 gpu=$3
  if [ -f "$EXP/runs/$e/exit_code" ]; then
    echo "$(date '+%T') skip $e (already done)"
    return 0
  fi
  if pgrep -f "run_one.sh $e " >/dev/null 2>&1; then
    echo "$(date '+%T') skip $e (already running)"
    return 0
  fi
  echo "$(date '+%T') launching $e on gpu $gpu"
  setsid nohup bash "$EXP/scripts/run_one.sh" "$e" "$cfg" "$gpu" 12 2 \
    > "$EXP/runs/$e.watcher.log" 2>&1 < /dev/null &
  sleep 3
}

wait_done hasac_nw_self_s2 && \
  launch a3_huber_delta1 "$EXP/configs/innovation/a3_huber_delta1.json" 0

if wait_done happo_nw_self_s2; then
  now=$(date +%H%M)
  if [ "$now" -le 1055 ]; then
    launch a4_critic_lr2.5e-4 "$EXP/configs/innovation/a4_critic_lr2.5e-4.json" 2
  else
    echo "$(date '+%T') skip a4: launch window closed ($now)"
  fi
fi
