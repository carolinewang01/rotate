#!/bin/bash
# Regenerate every figure and table in the paper that is produced by code.
# See docs/reproducibility.md for the full per-figure recipe.
#
# Run from the repo root with the paper's results downloaded into results/
# (python scripts/download_results.py), or point AHT_RESULTS_DIR at another tree.
#
# A GPU IS REQUIRED: these scripts restore orbax checkpoints, which fails under
# JAX_PLATFORMS=cpu.
#
#   conda activate oeaht
#   export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
#   PYTHONPATH=$PWD bash vis/make_paper_plots.sh
#
# Result paths per method live in vis/plot_globals.py.
#
# CACHING: summary metrics are cached per run dir. bar_charts and single_task_table take
# --no_cache / --no-cache; the others have no flag, so if result paths, normalization
# bounds or the CI code changed, clear the caches first:
#
#   python vis/clean_cache_files.py --force
#
# Confidence intervals bootstrap over (num_seeds, num_heldout_teammates); evaluation
# episodes are averaged out, not stacked onto rliable's runs axis.

set -euo pipefail

# --- Main body -------------------------------------------------------------------

# Core comparison, 7 methods x 6 tasks
python vis/bar_charts.py --plot_type core

# --- Appendix: ablations ----------------------------------------------------------

# Per-state vs per-trajectory regret, and the population ablation
python vis/bar_charts.py --plot_type ablations_state_vs_traj
python vis/bar_charts.py --plot_type ablations_pop
python vis/bar_charts.py --plot_type supplemental

# --- Appendix: per-teammate and aggregate views ------------------------------------

# Radar charts, one per task (per-heldout-teammate breakdown)
python vis/radar_charts.py --plot_type core

# rliable: per-task interval estimates + per-task probability of improvement.
# Also writes aggregate_interval_estimates.pdf, which the paper does not currently use.
# ~7 min on 20 workers; serial is ~2h.
python vis/rliable_plots.py --workers 20

# Learning curves over open-ended iterations, all ROTATE variants. SLOW (hours).
python vis/heldout_curves.py --plot_type all_rotate_vars

# --- Appendix: tables --------------------------------------------------------------

# Worst-case (min over heldout teammates) return   -> results/figures/worstcase_returns_table.md
python vis/worstcase_returns_table.py

# Unnormalized returns                             -> results/figures/unnormalized_returns_table.md
python vis/unnormalized_returns_table.py

# Partially observable results
python vis/single_task_table.py --task lbf-fov-2

# Cross-play diversity of the fixed heldout eval set
python vis/heldout_xp_tables.py

# Human proxy eval. The eval itself must be rerun to regenerate CIs -- the
# per-layout runs write markdown tables, not raw metrics, so the table builder alone
# cannot recompute intervals. Bootstrap unit here is the ego checkpoint (n = 3).
for t in cramped_room asymm_advantages counter_circuit coord_ring forced_coord; do
    python evaluation/run.py --config-name human_proxy_eval task=overcooked-v1/$t
done
python vis/human_proxy_table.py --save_dir results/tables

# --- Figures with their own recipes -------------------------------------------------
#
# Lambda sensitivity grids   vis/plot_returns_heatmap.py   (scripts/run_lambda_sweep.sh)
# Sabotage game              vis/plot_sabotage_heatmap.py, vis/plot_sabotage_histogram.py
# N-agent table              python vis/single_task_table.py --task lbf_2ego_2tm
# Appendix figures           vis/appendix_figures/*.py
#
