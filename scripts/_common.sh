#!/usr/bin/env bash
# Shared helpers for the scripts/run_*.sh launchers. Sourced, not executed.
# Run every launcher from the repo root:  PYTHONPATH=$PWD bash scripts/run_core.sh

if [[ ! -f open_ended_training/run.py ]]; then
  echo "run from the repo root" >&2; exit 1
fi
export PYTHONPATH="${PYTHONPATH:-$PWD}"

DRY_RUN="${DRY_RUN:-0}"
LABEL="${LABEL:-paper}"

# The six paper tasks. Override with TASKS="lbf overcooked-v1/coord_ring".
ALL_TASKS="lbf overcooked-v1/cramped_room overcooked-v1/asymm_advantages overcooked-v1/counter_circuit overcooked-v1/coord_ring overcooked-v1/forced_coord"
TASKS="${TASKS:-$ALL_TASKS}"

# Logging overrides shared by every training launcher.
LOG_FLAGS=(local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false)

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" != "1" ]]; then "$@"; fi
}

# Newest results/<task>/<alg>/<label>/<timestamp> directory.
latest_run_dir() {
  local parent="results/$1/$2/$3"
  { ls -1d "$parent"/*/ 2>/dev/null || true; } | sort | tail -n 1 | sed 's#/$##'
}
