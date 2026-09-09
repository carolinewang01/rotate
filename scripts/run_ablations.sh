#!/usr/bin/env bash
# ROTATE objective and population ablations, 3 seeds each.
#   ARMS="treg treg_lambda mixed_play without_pop ego_vs_pop" (default: all)
#   PYTHONPATH=$PWD ARMS="treg" TASKS="lbf" bash scripts/run_ablations.sh
#
# ego_vs_pop trains a PPO ego on the frozen population of a core ROTATE run and
# needs that run's checkpoints, i.e. run_core.sh with METHODS=rotate and
# SAVE_TRAIN_OUT=true first. Partner path convention:
#   results/<task>/rotate/<LABEL>/<timestamp>/saved_train_run/
# The newest timestamp is used; set ROTATE_RUN=<that dir> to pick one explicitly
# (single task only).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ARMS="${ARMS:-treg treg_lambda mixed_play without_pop ego_vs_pop}"
NUM_SEEDS="${NUM_SEEDS:-3}"
TRAIN_SEED="${TRAIN_SEED:-20374}"

COMMON=(run_heldout_eval=true algorithm.NUM_SEEDS="$NUM_SEEDS" algorithm.TRAIN_SEED="$TRAIN_SEED"
        local_logger.save_train_out=false "${LOG_FLAGS[@]}")

# LAMBDA_1 + LAMBDA_2 of the task's committed rotate config (traj_regret has one weight).
lambda_sum() {
  local cfg="open_ended_training/configs/algorithm/rotate/$1.yaml"
  awk '/^LAMBDA_[12]:/ {s += $2} END {print s}' "$cfg"
}

for arm in $ARMS; do
  for task in $TASKS; do
    case "$arm" in
      treg)
        run python open_ended_training/run.py task="$task" algorithm="rotate/$task" \
          label="$LABEL:treg" algorithm.CONF_OBJ_TYPE=traj_regret algorithm.LAMBDA_2=0 "${COMMON[@]}" ;;
      treg_lambda)
        run python open_ended_training/run.py task="$task" algorithm="rotate/$task" \
          label="$LABEL:treg_lambda" algorithm.CONF_OBJ_TYPE=traj_regret \
          algorithm.LAMBDA_2="$(lambda_sum "$task")" "${COMMON[@]}" ;;
      mixed_play)
        # COMEDI_ALPHA / COMEDI_BETA are set per task in
        # open_ended_training/configs/algorithm/rotate_with_mixed_play/<task>.yaml
        run python open_ended_training/run.py task="$task" algorithm="rotate_with_mixed_play/$task" \
          label="$LABEL" "${COMMON[@]}" ;;
      without_pop)
        run python open_ended_training/run.py task="$task" algorithm="rotate_without_pop/$task" \
          label="$LABEL" "${COMMON[@]}" ;;
      ego_vs_pop)
        partner="${ROTATE_RUN:-$(latest_run_dir "$task" rotate "$LABEL")}"
        if [[ -z "$partner" ]]; then
          if [[ "$DRY_RUN" == "1" ]]; then partner="results/$task/rotate/$LABEL/<timestamp>"
          else echo "no ROTATE run under results/$task/rotate/$LABEL" >&2; exit 1; fi
        fi
        run python ego_agent_training/run.py task="$task" algorithm="ppo_ego/$task" \
          label="$LABEL" run_heldout_eval=true algorithm.NUM_EGO_TRAIN_SEEDS="$NUM_SEEDS" \
          algorithm.partner_agent.path="$partner/saved_train_run/" \
          local_logger.save_train_out=false "${LOG_FLAGS[@]}" ;;
      *) echo "unknown arm: $arm" >&2; exit 1 ;;
    esac
  done
done
