#!/usr/bin/env bash
# Human-proxy (BC) evaluation of every method's ego agents on the 5 Overcooked layouts.
# Ego checkpoints are read from ego_set in evaluation/configs/human_proxy_eval.yaml;
# point those paths at your run_core.sh outputs (saved_train_run / ego_train_run).
#   PYTHONPATH=$PWD bash scripts/run_human_proxy.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"

LAYOUTS="${LAYOUTS:-cramped_room asymm_advantages counter_circuit coord_ring forced_coord}"

for t in $LAYOUTS; do
  run python evaluation/run.py --config-name human_proxy_eval task="overcooked-v1/$t"
done
run python vis/human_proxy_table.py --save_dir results/tables
