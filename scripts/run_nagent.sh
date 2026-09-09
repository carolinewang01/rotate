#!/usr/bin/env bash
# N-agent LBF (2 ego agents, 2 teammates): ROTATE and CoMeDi, 3 seeds.
#   PYTHONPATH=$PWD METHODS="rotate comedi" bash scripts/run_nagent.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"

METHODS="${METHODS:-rotate comedi}"
NUM_SEEDS="${NUM_SEEDS:-3}"
TASK=lbf_2ego_2tm

for method in $METHODS; do
  case "$method" in
    rotate) entry=open_ended_training/run.py ;;
    comedi) entry=teammate_generation/run.py ;;
    *) echo "unknown method: $method" >&2; exit 1 ;;
  esac
  run python "$entry" task="$TASK" algorithm="$method/$TASK" label="$LABEL" \
    run_heldout_eval=true algorithm.NUM_SEEDS="$NUM_SEEDS" \
    local_logger.save_train_out=false "${LOG_FLAGS[@]}"
done
