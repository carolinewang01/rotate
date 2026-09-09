#!/usr/bin/env bash
# Core result: ROTATE, Minimax, COLE, PAIRED (open_ended_training/run.py) and
# FCP, BRDiv, CoMeDi (teammate_generation/run.py) on the 6 paper tasks, 6 seeds.
#
#   PYTHONPATH=$PWD bash scripts/run_core.sh
#   METHODS="rotate comedi" TASKS="lbf" DRY_RUN=1 bash scripts/run_core.sh
#
# Seeds: each run vmaps NUM_SEEDS seeds derived from algorithm.TRAIN_SEED.
#   SEED_MODE=single (default): one run per (method, task), NUM_SEEDS=6, TRAIN_SEED=20374.
#   SEED_MODE=split: two runs of NUM_SEEDS=3 with TRAIN_SEED 20374 and 194857
#     (labels $LABEL and ${LABEL}_seeds2), the seeds used for the paper.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

METHODS="${METHODS:-rotate open_ended_minimax cole paired fcp brdiv comedi}"
SEED_MODE="${SEED_MODE:-single}"
SAVE_TRAIN_OUT="${SAVE_TRAIN_OUT:-true}"   # checkpoints are needed by run_ablations.sh (ego-vs-population),
                                            # run_human_proxy.sh and run_xp_matrix.sh

entry_point() {
  case "$1" in
    rotate|open_ended_minimax|cole|paired) echo open_ended_training/run.py ;;
    fcp|brdiv|comedi) echo teammate_generation/run.py ;;
    *) echo "unknown method: $1" >&2; exit 1 ;;
  esac
}

launch() {  # method task label num_seeds train_seed
  local method=$1 task=$2 label=$3 n=$4 seed=$5
  local extra=()
  if [[ "$(entry_point "$method")" == teammate_generation/run.py ]]; then
    # teammate_generation methods seed the ego stage separately
    extra+=(algorithm.ego_train_algorithm.TRAIN_SEED="$seed")
  fi
  run python "$(entry_point "$method")" task="$task" algorithm="$method/$task" \
    label="$label" run_heldout_eval=true \
    algorithm.NUM_SEEDS="$n" algorithm.TRAIN_SEED="$seed" \
    local_logger.save_train_out="$SAVE_TRAIN_OUT" "${LOG_FLAGS[@]}" ${extra[@]+"${extra[@]}"}
}

for method in $METHODS; do
  for task in $TASKS; do
    case "$SEED_MODE" in
      single) launch "$method" "$task" "$LABEL" 6 20374 ;;
      split)
        launch "$method" "$task" "$LABEL" 3 20374
        launch "$method" "$task" "${LABEL}_seeds2" 3 194857 ;;
      *) echo "SEED_MODE must be single or split" >&2; exit 1 ;;
    esac
  done
done
