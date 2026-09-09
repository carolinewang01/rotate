#!/usr/bin/env bash
# ROTATE lambda sensitivity grid: LAMBDA_1 x LAMBDA_2 over LAMBDAS, 3 seeds, shortened
# open-ended horizon. Output layout matches vis/plot_globals.py BENCHMARK_LAMBDA_SWEEP_PATHS:
#   results/<task>/rotate/gae_ps_regret_ts_weighted_lambda_sweep/lambda1-<l1>_lambda2-<l2>/
#
#   PYTHONPATH=$PWD TASK=lbf bash scripts/run_lambda_sweep.sh
#   LAMBDAS="0 2 4" LAMBDAS_2="0 4" ITERS=8 TASK=overcooked-v1/counter_circuit bash scripts/run_lambda_sweep.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"

TASK="${TASK:-lbf}"
LAMBDAS="${LAMBDAS:-0 1 2 3 4}"
LAMBDAS_2="${LAMBDAS_2:-$LAMBDAS}"
NUM_SEEDS="${NUM_SEEDS:-3}"
TRAIN_SEED="${TRAIN_SEED:-20374}"
CONF_OBJ_TYPE="${CONF_OBJ_TYPE:-gae_ps_regret_ts_weighted}"

# Open-ended iterations used for the paper's grids, per task.
default_iters() {
  case "$1" in
    lbf) echo 8 ;;
    overcooked-v1/cramped_room) echo 18 ;;
    overcooked-v1/asymm_advantages) echo 15 ;;
    overcooked-v1/counter_circuit) echo 10 ;;
    overcooked-v1/coord_ring) echo 10 ;;
    overcooked-v1/forced_coord) echo 15 ;;
    *) echo 10 ;;
  esac
}
ITERS="${ITERS:-$(default_iters "$TASK")}"

for l1 in $LAMBDAS; do
  for l2 in $LAMBDAS_2; do
    run python open_ended_training/run.py task="$TASK" algorithm="rotate/$TASK" \
      label="${CONF_OBJ_TYPE}_lambda_sweep/lambda1-${l1}_lambda2-${l2}" \
      run_heldout_eval=true \
      algorithm.CONF_OBJ_TYPE="$CONF_OBJ_TYPE" algorithm.LAMBDA_1="$l1" algorithm.LAMBDA_2="$l2" \
      algorithm.NUM_OPEN_ENDED_ITERS="$ITERS" \
      algorithm.NUM_SEEDS="$NUM_SEEDS" algorithm.TRAIN_SEED="$TRAIN_SEED" \
      local_logger.save_train_out=false "${LOG_FLAGS[@]}"
  done
done
