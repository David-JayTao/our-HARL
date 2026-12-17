#!/usr/bin/env bash
# Launch one ICLR 2024 Fig. 10(c) experiment.
# Usage: run_train.sh ALGO [extra train.py args...]
# ALGO in {mappo,happo,hasac}; seed is fixed to 1 by the config.
set -uo pipefail
ALGO="$1"; shift || true
EXP=/root/autodl-tmp/our-HARL/experiments/iclr2024_lag_fig10c
ROOT=/root/autodl-tmp/our-HARL
LOGDIR="$EXP/logs/$ALGO"
mkdir -p "$LOGDIR" "$EXP/checkpoints/$ALGO" "$EXP/data" "$EXP/figures"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate harl
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HARL_PROFILE_JSONL="$LOGDIR/profile.jsonl"

{
  echo "algo=$ALGO"
  echo "config=$EXP/configs/${ALGO}_seed1.json"
  echo "config_sha256=$(sha256sum "$EXP/configs/${ALGO}_seed1.json" | cut -d' ' -f1)"
  echo "git_sha=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "start=$(date -Is)"
  echo "host=$(hostname)"
  echo "python=$(python --version 2>&1)"
  echo "args=$*"
} | tee "$LOGDIR/launch.log"

python examples/train.py \
  --load_config "$EXP/configs/${ALGO}_seed1.json" \
  --exp_name "${ALGO}_seed1" \
  --log_dir "$LOGDIR" \
  "$@" > "$LOGDIR/stdout.log" 2>&1
RC=$?
echo "end=$(date -Is) rc=$RC" | tee -a "$LOGDIR/launch.log"
echo "RC=$RC" > "$LOGDIR/exit_code"
exit "$RC"
