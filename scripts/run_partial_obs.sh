#!/usr/bin/env bash
# Partially observable LBF (fov 2): IPPO self-play teams -> belief model ->
# recurrent ROTATE, grounded-belief ROTATE, recurrent CoMeDi.
#   STEPS="ippo belief rotate rotate_grounded comedi" (default: all, in order)
#   PYTHONPATH=$PWD bash scripts/run_partial_obs.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"

STEPS="${STEPS:-ippo belief rotate rotate_grounded comedi}"
NUM_SEEDS="${NUM_SEEDS:-3}"
IPPO_LABEL="belief_data_teams"
# Must match ENV_KWARGS.belief_checkpoint in open_ended_training/configs/task/lbf-fov-2-grounded.yaml
BELIEF_CKPT="results/lbf-fov-2/belief_model/belief_model_checkpoint_lbf-fov-2_ippo.msgpack"

for step in $STEPS; do
  case "$step" in
    ippo)
      # 7 self-play teams; seeds 0-4 train the belief model, 5-6 are held out for its eval
      run python marl/run.py algorithm=ippo/lbf-fov-2 task=lbf-fov-2 \
        algorithm.NUM_SEEDS=7 label="$IPPO_LABEL" logger.mode=disabled ;;
    belief)
      ippo_run="${IPPO_RUN:-$(latest_run_dir lbf-fov-2 ippo "$IPPO_LABEL")}"
      if [[ -z "$ippo_run" ]]; then
        if [[ "$DRY_RUN" == "1" ]]; then ippo_run="results/lbf-fov-2/ippo/$IPPO_LABEL/<timestamp>"
        else echo "no IPPO run under results/lbf-fov-2/ippo/$IPPO_LABEL" >&2; exit 1; fi
      fi
      run mkdir -p "$(dirname "$BELIEF_CKPT")"
      run python scripts/belief_model/train_belief.py --env lbf-fov-2 --data ippo \
        --ippo_run "$ippo_run" --ippo_seeds 0,1,2,3,4 --save_path "$BELIEF_CKPT" ;;
    rotate)
      run python open_ended_training/run.py algorithm=rotate/lbf-fov-2 task=lbf-fov-2 \
        label="$LABEL" algorithm.NUM_SEEDS="$NUM_SEEDS" run_heldout_eval=true \
        local_logger.save_train_out=false "${LOG_FLAGS[@]}" ;;
    rotate_grounded)
      run python open_ended_training/run.py algorithm=rotate/lbf-fov-2-grounded task=lbf-fov-2-grounded \
        label="$LABEL" algorithm.NUM_SEEDS="$NUM_SEEDS" run_heldout_eval=true \
        local_logger.save_train_out=false "${LOG_FLAGS[@]}" ;;
    comedi)
      run python teammate_generation/run.py algorithm=comedi/lbf-fov-2 task=lbf-fov-2 \
        label="$LABEL" algorithm.NUM_SEEDS="$NUM_SEEDS" run_heldout_eval=true \
        local_logger.save_train_out=false "${LOG_FLAGS[@]}" ;;
    *) echo "unknown step: $step" >&2; exit 1 ;;
  esac
done

# Table: python vis/single_task_table.py --task lbf-fov-2
