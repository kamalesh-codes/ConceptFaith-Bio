#!/usr/bin/env bash
set -euo pipefail
cd /home/iris/paper/scripts
PY=/home/iris/.pyenv/shims/python3
for mode in primary random plate; do
  echo "=== START $mode $(date) ==="
  $PY run_profile_models.py --mode "$mode" --models BB-LR,BB-MLP,CO-TRUE,vCBM,mCBM --seeds 0,1,2,3,4 > "/home/iris/paper/experiments/runs/$mode/full_suite.log" 2>&1
  echo "=== DONE $mode $(date) ==="
done
