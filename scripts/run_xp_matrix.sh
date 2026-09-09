#!/usr/bin/env bash
# Cross-play matrices.
#   heldout: held-out teammates x their best responses (evaluation/run.py -cn heldout_xp_eval_set);
#            BR checkpoints are fetched per task and deleted afterwards.
#   rotate:  ROTATE confederates x co-trained BRs via scripts/fast_xp_matrix.py, driven by
#            evaluation/configs/heldout_xp_rotate_<name>.yaml (copy
#            heldout_xp_rotate_lbf.example.yaml and set run_path to a run with saved_train_run).
#   PYTHONPATH=$PWD SETS="heldout" bash scripts/run_xp_matrix.sh
#   PYTHONPATH=$PWD SETS="rotate" ROTATE_XP_CONFIGS="heldout_xp_rotate_lbf heldout_xp_rotate_cc" bash scripts/run_xp_matrix.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SETS="${SETS:-heldout rotate}"
ROTATE_XP_CONFIGS="${ROTATE_XP_CONFIGS:-heldout_xp_rotate_lbf heldout_xp_rotate_cc}"
NUM_EPS="${NUM_EPS:-64}"
OUT_ROOT="${OUT_ROOT:-results_xp}"

for s in $SETS; do
  case "$s" in
    heldout)
      for task in $TASKS; do
        run python scripts/download_heldout_br.py --task "$task"
        run python evaluation/run.py -cn heldout_xp_eval_set task="$task"
        run python scripts/download_heldout_br.py --task "$task" --cleanup
      done
      run python vis/heldout_xp_tables.py ;;
    rotate)
      for cfg in $ROTATE_XP_CONFIGS; do
        name="${cfg#heldout_xp_rotate_}"
        max_steps=128
        [[ "$name" != lbf ]] && max_steps=400   # Overcooked episodes are longer
        run mkdir -p "$OUT_ROOT/$name"
        run python scripts/fast_xp_matrix.py --config "$cfg" --num-eps "$NUM_EPS" \
          --max-steps "$max_steps" --out "$OUT_ROOT/$name/xp_matrix_raw.npz"
        run python vis/plot_xp_matrix.py --npz "$OUT_ROOT/$name/xp_matrix_raw.npz"
      done ;;
    *) echo "unknown set: $s" >&2; exit 1 ;;
  esac
done
