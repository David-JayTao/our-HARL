#!/usr/bin/env bash
# Launch one HARL LAG training run.
# Usage: run_one.sh EXP_ID CONFIG_JSON GPU THREADS TORCH_THREADS [extra train.py args...]
set -uo pipefail

EXP_ID="$1"
CONFIG="$2"
GPU="$3"
THREADS="${4:-12}"
TORCH_THREADS="${5:-4}"
shift 5 || true

ROOT=/root/autodl-tmp/our-HARL
OUT="$ROOT/experiments/2026-12-06/runs/$EXP_ID"
mkdir -p "$OUT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate harl
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HARL_PROFILE_JSONL="$OUT/profile.jsonl"

GIT_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
{
  echo "exp_id=$EXP_ID"
  echo "config=$CONFIG"
  echo "config_sha256=$(sha256sum "$CONFIG" | cut -d' ' -f1)"
  echo "git_sha=$GIT_SHA"
  echo "gpu=$GPU"
  echo "n_rollout_threads=$THREADS"
  echo "torch_threads=$TORCH_THREADS"
  echo "host=$(hostname)"
  echo "start=$(date -Is)"
  echo "python=$(python --version 2>&1)"
} | tee "$OUT/launch.log"

python examples/train.py --load_config "$CONFIG" --exp_name "$EXP_ID" \
  --log_dir "$OUT/results" --n_rollout_threads "$THREADS" --torch_threads "$TORCH_THREADS" "$@" \
  >> "$OUT/stdout.log" 2>&1
RC=$?
echo "end=$(date -Is) rc=$RC" | tee -a "$OUT/launch.log"
echo "RC=$RC" > "$OUT/exit_code"
exit "$RC"
