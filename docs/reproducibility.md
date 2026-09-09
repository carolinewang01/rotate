# Reproducing the ROTATE paper results

This document lists, for every figure and table in the paper, the training runs it depends on, the evaluation that produces the metrics, and the visualization command that renders it. All commands are run from the repository root inside the `oeaht` conda environment with `PYTHONPATH=$PWD`. Every visualization script restores orbax checkpoints and therefore requires a GPU (`JAX_PLATFORMS=cpu` does not work).

Two shortcuts apply throughout:

- You do not need to retrain anything to regenerate the main figures and tables. `python scripts/download_results.py` fetches the evaluated runs used in the paper into `results/`, after which the `vis/` commands below run as written. The sections whose inputs are not part of the download (the full per-iteration population of a ROTATE run) say so explicitly.
- Every launcher in `scripts/` writes runs under the label `paper`, which is the label the visualization code looks for. If you retrain with a different label (`LABEL=<name>`), edit the result paths in `vis/plot_globals.py`.

## Setup

```bash
git clone <repo-url> && cd rotate
conda create -n oeaht python=3.11 && conda activate oeaht
pip install -r requirements.txt          # see docs/install_instructions.md for the JAX/CUDA pairing
export PYTHONPATH=$PWD
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/download_results.py       # results/ and eval_teammates/ from the HF dataset carolinewang01/rotate (~2.7 GB)
```

`scripts/download_results.py` fetches two directories from the Hugging Face dataset [`carolinewang01/rotate`](https://huggingface.co/datasets/carolinewang01/rotate): `eval_teammates/`, the fixed heldout teammate set used by every evaluation in the paper, and `results/`, the evaluated paper runs together with the normalization bounds (`results/<task>/best_heldout_returns.json`). Options: `--no-checkpoints` (metrics and eval teammates only), `--task <task>` (repeatable), `--no-eval-teammates`, `--dest <dir>`. To keep the dataset small, each run ships only its `.hydra/config.yaml`, `run.log`, `heldout_eval_metrics/`, and the pruned final checkpoints; intermediate open-ended iterations are not included.

Optional: to keep the paper data apart from your own runs, download it elsewhere and point the plotting scripts at it with `AHT_RESULTS_DIR` (the only environment variable the `vis/` scripts read; default `<repo>/results`):

```bash
python scripts/download_results.py --dest ~/rotate_paper_data
export AHT_RESULTS_DIR=~/rotate_paper_data/results
```

The evaluation configs reference `eval_teammates/` relative to the repo root, so re-running an evaluation with a relocated download needs `ln -s ~/rotate_paper_data/eval_teammates eval_teammates`; plotting does not.

Weights & Biases is needed only for the two training-curve figures (`vis/plot_returns_heatmap.py` train modes and `vis/appendix_figures/train_regret_curves.py`), which read per-iteration training metrics from your own wandb-logged runs; the dataset does not include them. Run `wandb login` once and, if the runs should go to a team rather than your default entity, set `WANDB_ENTITY` before training. Everything else works with `logger.mode=disabled`.

## Result directory layout

Every entry point writes to

```
results/<task>/<method>/paper/<YYYY-MM-DD_HH-MM-SS>/
    .hydra/config.yaml           # resolved Hydra config
    run.log                      # stdout of the run
    heldout_eval_metrics/        # evaluation of the ego agent against the heldout set
    saved_train_run/             # final checkpoints (open-ended methods; CoMeDi/FCP/BRDiv populations)
    ego_train_run/               # ego checkpoints (two-stage methods)
    cached_summary_metrics.pkl   # written by vis/ on first load
```

where `<task>` is one of `lbf`, `overcooked-v1/{cramped_room,asymm_advantages,counter_circuit,coord_ring,forced_coord}`, `lbf-fov-2`, `lbf-fov-2-grounded`, `lbf_2ego_2tm`, `simple_sabotage`, and `<method>` is the algorithm config name (`rotate`, `rotate_without_pop`, `rotate_with_mixed_play`, `open_ended_minimax`, `paired`, `cole`, `comedi`, `brdiv`, `fcp`, `ippo`) or, for the ego-only entry point, `ppo_ego_s5`. ROTATE variants selected by overrides rather than by a separate config name use a suffixed label: `results/<task>/rotate/paper:treg/<run>` and `results/<task>/rotate/paper:treg_lambda/<run>` for the objective ablations, and `results/<task>/rotate/<objective>_lambda_sweep/lambda1-<l1>_lambda2-<l2>/<run>` for the lambda sweeps.

The visualization scripts pick the most recent run under each method directory, restricted to runs that contain a non-empty `heldout_eval_metrics/`. Summary metrics are cached per run in `cached_summary_metrics.pkl`; if you change normalization bounds or result paths, clear the caches with

```bash
python vis/clean_cache_files.py --force
```

`vis/bar_charts.py` also accepts `--no_cache` and `vis/single_task_table.py` accepts `--no-cache`. The results root can be redirected with the environment variable `AHT_RESULTS_DIR` (default `<repo>/results`).

## Evaluation protocol

All heldout evaluations share `evaluation/configs/global_heldout_settings.yaml`: 64 evaluation episodes per (ego seed, heldout teammate) pair, evaluation seed 34957, and normalized returns. Returns are normalized per heldout teammate using the `performance_bounds` of that file: the lower bound is the configured lower bound (0) and the upper bound is the best return observed for that teammate across all methods, floored at the configured upper bound, which is the return of the teammate's own best response (`evaluation/configs/global_heldout_xp_br.yaml`). The upper bounds are stored in `results/<task>/best_heldout_returns.json` (included in the download) and can be recomputed from the runs in `results/`:

```bash
python vis/compute_best_returns.py compute            # all tasks; add --tasks <task> ... to restrict, --force to overwrite
python vis/compute_best_returns.py show --tasks lbf   # print the stored bounds
```

If `results/figures/heldout_xp_tables/<task>_xp_raw.csv` exists (see the heldout cross-play section), its diagonal is used as an additional candidate for the upper bound.

The task metric is `percent_eaten` for LBF and `base_return` (unshaped reward) for Overcooked. Confidence intervals are 95% bootstrap intervals over (training seeds x heldout teammates) unless stated otherwise.

## Training all methods

`scripts/run_core.sh` trains every method on every task with the paper hyperparameters and runs the heldout evaluation at the end of each run. The launchers are configured through environment variables (`DRY_RUN=1` prints the commands without running them):

```bash
bash scripts/run_core.sh                                  # all methods, all six tasks
METHODS="rotate comedi" bash scripts/run_core.sh          # a subset of methods
TASKS="lbf overcooked-v1/counter_circuit" bash scripts/run_core.sh   # a subset of tasks
SEED_MODE=split bash scripts/run_core.sh                  # the two 3-seed batches used for the paper
```

Seeds are vmapped inside one process (`algorithm.NUM_SEEDS`, `algorithm.TRAIN_SEED`), so a 6-seed run occupies one GPU. `SEED_MODE=split` reproduces the paper's two 3-seed batches (seeds 20374 and 194857, labels `paper` and `paper_seeds2`). The launcher is a thin wrapper around the entry points; the equivalent direct commands are

```bash
# open-ended methods: rotate, rotate_without_pop, rotate_with_mixed_play, open_ended_minimax, paired, cole
python open_ended_training/run.py task=<task> algorithm=rotate/<task> label=paper run_heldout_eval=true \
    algorithm.NUM_SEEDS=6 algorithm.TRAIN_SEED=20374 local_logger.save_train_out=true \
    local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false

# two-stage teammate-generation methods: comedi, brdiv, fcp (ego training is included in the run)
python teammate_generation/run.py task=<task> algorithm=comedi/<task> label=paper run_heldout_eval=true \
    algorithm.NUM_SEEDS=6 algorithm.TRAIN_SEED=20374 algorithm.ego_train_algorithm.TRAIN_SEED=20374 \
    local_logger.save_train_out=true local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false

# ego training against a fixed population (population ablation, see below)
python ego_agent_training/run.py task=<task> algorithm=ppo_ego/<task> label=paper run_heldout_eval=true

# self-play IPPO (belief-model data for the partial-observability experiment)
python marl/run.py task=<task> algorithm=ippo/<task> label=paper
```

Core results use 6 seeds per method and task; ablations, lambda sweeps, and the partially observable and n-agent experiments use 3 seeds. `run_core.sh` keeps `local_logger.save_train_out=true` (`SAVE_TRAIN_OUT=false` to disable) because the full population of a ROTATE run is the input to the ego-vs-population ablation, the learning curves, the cross-play matrices, the convention clustering, and the best-response quality check. All other launchers pass `local_logger.save_train_out=false`.

---

## Core comparison bar chart

Normalized heldout return of ROTATE and six baselines (Minimax, PAIRED, COLE, CoMeDi, BRDiv, FCP) on six tasks, mean over 6 seeds with 95% bootstrap CIs.

- Training: `bash scripts/run_core.sh`
- Evaluation: run automatically at the end of training (`run_heldout_eval=true`).
- Visualization:
  ```bash
  python vis/bar_charts.py --plot_type core --no_cache
  ```
- Output: `results/figures/all_tasks_comparison_core_br_normalization.pdf`

## Lambda sensitivity

Normalized heldout return of ROTATE as a function of `LAMBDA_1` (weight of the best-response return term in the cross-play objective) and `LAMBDA_2` (weight in the self-play objective). One heatmap per task, for evaluation return and for training return.

- Training: `TASK=<task> bash scripts/run_lambda_sweep.sh` trains the 5 x 5 grid `LAMBDA_1, LAMBDA_2 in {0,1,2,3,4}` (`LAMBDAS`, `LAMBDAS_2` to change the grid) with 3 seeds each and a reduced number of open-ended iterations (`ITERS`; default 8 for LBF, 18 for cramped room, 15 for asymmetric advantages and forced coordination, 10 for counter circuit and coordination ring). Each arm is equivalent to
  ```bash
  python open_ended_training/run.py task=<task> algorithm=rotate/<task> \
      label=gae_ps_regret_ts_weighted_lambda_sweep/lambda1-${L1}_lambda2-${L2} run_heldout_eval=true \
      algorithm.LAMBDA_1=${L1} algorithm.LAMBDA_2=${L2} algorithm.NUM_OPEN_ENDED_ITERS=<iters> \
      algorithm.NUM_SEEDS=3 algorithm.TRAIN_SEED=20374 local_logger.save_train_out=false \
      local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  The sweep root per task is `LAMBDA_SWEEP_LABEL` in `vis/plot_globals.py` (`results/<task>/rotate/gae_ps_regret_ts_weighted_lambda_sweep/`).
- Evaluation: heldout evaluation at the end of each arm.
- Visualization:
  ```bash
  python vis/plot_returns_heatmap.py --task overcooked-v1/cramped_room --mode eval   # single task
  python vis/plot_returns_heatmap.py --mode eval_all                                 # appendix, eval
  python vis/plot_returns_heatmap.py --mode train_all                                # appendix, train
  ```
- Outputs: `results/figures/<task>/returns_heatmap_eval_br_normalization.pdf`, `results/figures/all_tasks_eval_returns_heatmap_br_normalization.pdf`, `results/figures/all_tasks_train_returns_heatmap.pdf`. The `eval` modes work from the downloaded runs. The `train` modes read the confederate's training return from Weights & Biases (each run's `wandb-summary.json`, or the wandb API; cached in `results/figures/train_return_wandb_cache.json`), so they require your own wandb-logged sweep runs.

## Sabotage matrix game

The `simple_sabotage` task is a 5-step matrix game in which the confederate can sabotage its own best response. The sabotage heatmap shows the probability of sabotage over `(LAMBDA_1, LAMBDA_2)` for the per-state regret objective and over `LAMBDA_2` for the per-trajectory objective; the sabotage histogram shows the per-state distribution of the sabotage probability for one arm of each objective.

- Training: two lambda sweeps on `simple_sabotage` (5 open-ended iterations, 3 seeds each):
  ```bash
  TASK=simple_sabotage ITERS=5 LAMBDAS="0 1 2 3 4 5" bash scripts/run_lambda_sweep.sh                            # per-state grid
  TASK=simple_sabotage ITERS=5 LAMBDAS="0" LAMBDAS_2="0 1 2 3 4 5" CONF_OBJ_TYPE=traj_regret bash scripts/run_lambda_sweep.sh   # per-trajectory arm
  ```
  These write `results/simple_sabotage/rotate/gae_ps_regret_ts_weighted_lambda_sweep/lambda1-<l1>_lambda2-<l2>/<run>` and `results/simple_sabotage/rotate/traj_regret_lambda_sweep/lambda1-0_lambda2-<l2>/<run>` (`SABOTAGE_LAMBDA_SWEEP_PATHS` in `vis/plot_globals.py`). The per-trajectory objective has a single weight, `LAMBDA_2`. The histogram uses the per-state arm `LAMBDA_1=2, LAMBDA_2=2` and the per-trajectory arm `LAMBDA_2=0` (`SABOTAGE_HIST_PATHS`).
- Evaluation: none; the scripts below enumerate reachable states of the game and query the saved confederate policies (`saved_train_run/`) directly.
- Visualization:
  ```bash
  python vis/plot_sabotage_heatmap.py --recompute --metric mean      # heatmap (also --metric proportion --threshold 0.9)
  python vis/plot_sabotage_histogram.py --recompute                  # histogram
  ```
- Outputs: `results/figures/sabotage_heatmap_mean.pdf`, `results/figures/sabotage_histogram_all.pdf`

## Appendix

The remaining figures and tables appear in the appendix of the paper.

### Radar charts (per-teammate breakdown)

One chart per task showing the normalized return of every method against each individual heldout teammate.

- Training and evaluation: same runs as the core comparison.
- Visualization: `python vis/radar_charts.py --plot_type core`
- Output: `results/figures/<task>/radar_core_br_normalization.pdf`

### Rliable interval estimates and probability of improvement

Per-task interval estimates (IQM, mean, median) and per-task probability that ROTATE outperforms each baseline, computed with `rliable` over (seeds x heldout teammates).

- Training and evaluation: same runs as the core comparison.
- Visualization: `python vis/rliable_plots.py --workers 20`
- Outputs: `results/figures/rliable/per_task_interval_estimates.pdf`, `results/figures/rliable/per_task_probability_of_improvement.pdf`, and `results/figures/rliable/aggregate_interval_estimates.pdf` (not used in the paper).

### Worst-case and unnormalized return tables

Worst-case: for each method and task, the minimum over heldout teammates of the normalized return, with its CI. Unnormalized: mean raw task metric.

- Training and evaluation: same runs as the core comparison.
- Visualization:
  ```bash
  python vis/worstcase_returns_table.py
  python vis/unnormalized_returns_table.py
  ```
- Outputs: `results/figures/worstcase_returns_table.md`, `results/figures/unnormalized_returns_table.md`

### Human proxy evaluation

Normalized return of each method's final ego agent when paired with a behavior-cloned human proxy on the five Overcooked layouts. The bootstrap unit here is the ego checkpoint (n = 3 per method and layout), because each layout run writes a summary table rather than raw per-episode metrics.

- Training: same runs as the core comparison. `evaluation/configs/human_proxy_eval.yaml` lists the ego checkpoints under `results/overcooked-v1/<layout>/<method>/paper/<run>/{saved_train_run,ego_train_run}`; point these at your own runs if you retrain.
- Evaluation and visualization:
  ```bash
  bash scripts/run_human_proxy.sh            # LAYOUTS="cramped_room coord_ring" to restrict
  # equivalent to
  for t in cramped_room asymm_advantages counter_circuit coord_ring forced_coord; do
      python evaluation/run.py --config-name human_proxy_eval task=overcooked-v1/$t
  done
  python vis/human_proxy_table.py --save_dir results/tables
  ```
- Output: `results/tables/human_proxy_all_baselines.{md,tex,csv}`. Normalization bounds for the proxy are the `bc_proxy` entries in `human_proxy_eval.yaml`.

### ROTATE learning curves over open-ended iterations

Normalized heldout return of the ego agent after each open-ended iteration, for ROTATE and its variants (per-trajectory regret, mixed play, no population).

- Training: ROTATE from `scripts/run_core.sh` plus the ablation runs from `scripts/run_ablations.sh` (below). The curves are read from the per-iteration checkpoints of each run, which the downloaded dataset does not contain (it ships only the final iteration). Regenerating this figure therefore requires locally trained runs; the ROTATE run must be saved with `local_logger.save_train_out=true` (`SAVE_TRAIN_OUT=true`, the `run_core.sh` default).
- Visualization: `python vis/heldout_curves.py --plot_type all_rotate_vars` (slow: this evaluates every checkpoint of every run).
- Output: `results/figures/<task>/heldout_curves_all_rotate_vars_br_normalization.pdf`

### Per-state vs per-trajectory regret ablation

Compares the default timestep-weighted per-state regret objective with the per-trajectory regret objective at matched weights.

- Training: `ARMS="treg treg_lambda" bash scripts/run_ablations.sh`. This trains, per task and with 3 seeds,
  ```bash
  # per-trajectory regret, no best-response return term
  python open_ended_training/run.py task=<task> algorithm=rotate/<task> label=paper:treg run_heldout_eval=true \
      algorithm.CONF_OBJ_TYPE=traj_regret algorithm.LAMBDA_2=0 algorithm.NUM_SEEDS=3 algorithm.TRAIN_SEED=20374 \
      local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  # per-trajectory regret, best-response return weighted by LAMBDA_1 + LAMBDA_2 of the per-state config
  python open_ended_training/run.py task=<task> algorithm=rotate/<task> label=paper:treg_lambda run_heldout_eval=true \
      algorithm.CONF_OBJ_TYPE=traj_regret algorithm.LAMBDA_2=<L1+L2> algorithm.NUM_SEEDS=3 algorithm.TRAIN_SEED=20374 \
      local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  The per-trajectory objective has a single weight, so `LAMBDA_1` is ignored and `LAMBDA_2` is set to the sum of the task's per-state weights (8 for LBF and cramped room; 9 for asymmetric advantages; 6 for counter circuit; 20 for coordination ring; 7 for forced coordination). Runs land in `results/<task>/rotate/paper:treg/` and `results/<task>/rotate/paper:treg_lambda/` (`ABLATIONS_STATE_VS_TRAJ` in `vis/plot_globals.py`).
- Evaluation: heldout evaluation at the end of training.
- Visualization: `python vis/bar_charts.py --plot_type ablations_state_vs_traj`
- Output: `results/figures/all_tasks_comparison_ablations_state_vs_traj_br_normalization.pdf`

### Mixed-play ablation

ROTATE with the confederate trained on CoMeDi-style mixed-play episodes instead of the regret objective.

- Training: `ARMS=mixed_play bash scripts/run_ablations.sh`, equivalent to
  ```bash
  python open_ended_training/run.py task=<task> algorithm=rotate_with_mixed_play/<task> label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 algorithm.TRAIN_SEED=20374 local_logger.save_train_out=false \
      local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  Runs land in `results/<task>/rotate_with_mixed_play/paper/` (`SUPPLEMENTAL` in `vis/plot_globals.py`).
- Evaluation: heldout evaluation at the end of training.
- Visualization: `python vis/bar_charts.py --plot_type supplemental`
- Output: `results/figures/all_tasks_comparison_supplemental_br_normalization.pdf`

### Population ablations

Two variants: (a) ROTATE without a population, in which the ego agent trains only against the confederates of the current iteration; (b) a fresh ego agent trained from scratch against the final ROTATE population.

- Training: `ARMS="without_pop ego_vs_pop" bash scripts/run_ablations.sh`, equivalent to
  ```bash
  # (a) no population
  python open_ended_training/run.py task=<task> algorithm=rotate_without_pop/<task> label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 algorithm.TRAIN_SEED=20374 local_logger.save_train_out=false \
      local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  # (b) ego agent trained against the saved ROTATE population
  python ego_agent_training/run.py task=<task> algorithm=ppo_ego/<task> label=paper run_heldout_eval=true \
      algorithm.NUM_EGO_TRAIN_SEEDS=3 algorithm.partner_agent.path=results/<task>/rotate/paper/<run>/saved_train_run/ \
      local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  Variant (b) loads the full confederate buffer of the ROTATE run (`ckpt_key: final_buffer`), which is only written when the ROTATE run is saved with `local_logger.save_train_out=true`; the downloaded dataset contains only the pruned final checkpoints, so this arm requires a locally trained ROTATE run (`run_core.sh` with `METHODS=rotate`). The launcher picks the newest `results/<task>/rotate/paper/` run; set `ROTATE_RUN=<run dir>` to pin one. Runs land in `results/<task>/rotate_without_pop/paper/` and `results/<task>/ppo_ego_s5/paper/` (`ABLATIONS_POP` in `vis/plot_globals.py`).
- Evaluation: heldout evaluation at the end of training.
- Visualization: `python vis/bar_charts.py --plot_type ablations_pop`
- Output: `results/figures/all_tasks_comparison_ablations_pop_br_normalization.pdf`

### Partial observability (belief model pipeline)

Normalized heldout return on `lbf-fov-2`, a partially observable LBF variant with a field of view of 2, for recurrent ROTATE, ROTATE with a grounded belief model, and recurrent CoMeDi. The grounded variant replaces the ego agent's recurrent network with an MLP whose observation is augmented with the output of a belief model trained separately on self-play data.

- Training: `bash scripts/run_partial_obs.sh` (`STEPS="ippo belief rotate rotate_grounded comedi"` selects stages), which runs the following in order.
  ```bash
  # 1. self-play IPPO to generate belief-model training data (7 seeds; seeds 0-4 train the belief model, 5-6 evaluate it)
  python marl/run.py algorithm=ippo/lbf-fov-2 task=lbf-fov-2 algorithm.NUM_SEEDS=7 label=belief_data_teams logger.mode=disabled
  # 2. belief model
  python scripts/belief_model/train_belief.py --env lbf-fov-2 --data ippo \
      --ippo_run results/lbf-fov-2/ippo/belief_data_teams/<run> --ippo_seeds 0,1,2,3,4 \
      --save_path results/lbf-fov-2/belief_model/belief_model_checkpoint_lbf-fov-2_ippo.msgpack
  python scripts/belief_model/eval_belief_accuracy.py --env lbf-fov-2 \
      --ippo_run results/lbf-fov-2/ippo/belief_data_teams/<run> --ippo_eval_seeds 5,6 \
      --checkpoints results/lbf-fov-2/belief_model/belief_model_checkpoint_lbf-fov-2_ippo.msgpack
  # 3. recurrent ROTATE, grounded ROTATE, recurrent CoMeDi (3 seeds each)
  python open_ended_training/run.py task=lbf-fov-2 algorithm=rotate/lbf-fov-2 label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  python open_ended_training/run.py task=lbf-fov-2-grounded algorithm=rotate/lbf-fov-2-grounded label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  python teammate_generation/run.py task=lbf-fov-2 algorithm=comedi/lbf-fov-2 label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  The grounded task config `lbf-fov-2-grounded` reads the belief checkpoint path from its `belief_checkpoint` field (`BELIEF_CKPT` in the launcher). Recurrent teammates are enabled in these configs with `PARTNER_ACTOR_TYPE: s5` (ROTATE) and `ACTOR_TYPE: s5` (CoMeDi); the MLP teammate remains the default everywhere else.
- Evaluation: heldout evaluation at the end of training against the `lbf-fov-2` heldout set (the same sequential-fruit heuristics as `lbf`, observed with the reduced field of view).
- Visualization: `python vis/single_task_table.py --task lbf-fov-2 --save-dir results/tables`
- Output: `results/tables/lbf-fov-2_comparison.{md,tex}` (add `--formats md latex csv` for CSV); result paths in `PARTIAL_OBS_PATHS` of `vis/plot_globals.py` (`lbf-fov-2/{rotate,comedi}/paper`, `lbf-fov-2-grounded/rotate/paper`).

### N-agent LBF

Normalized heldout return on `lbf_2ego_2tm`, a 4-agent LBF task with two ego agents (slots 0 and 1) and two teammate slots, for ROTATE and CoMeDi at an equal timestep budget. During evaluation both teammate slots are filled with copies of the same heldout teammate.

- Training: `bash scripts/run_nagent.sh` (`METHODS="rotate comedi"`), equivalent to
  ```bash
  python open_ended_training/run.py task=lbf_2ego_2tm algorithm=rotate/lbf_2ego_2tm label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  python teammate_generation/run.py task=lbf_2ego_2tm algorithm=comedi/lbf_2ego_2tm label=paper run_heldout_eval=true \
      algorithm.NUM_SEEDS=3 local_logger.save_train_out=false local_logger.save_eval_out=true logger.log_eval_out=true logger.log_train_out=false
  ```
  The ego slots are set by `EGO_INDICES` in the task config.
- Evaluation: n-agent heldout evaluation (`evaluation/n_agent_heldout_eval.py`) at the end of training.
- Visualization: `python vis/single_task_table.py --task lbf_2ego_2tm --save-dir results/tables`
- Output: `results/tables/lbf_2ego_2tm_comparison.{md,tex}`; result paths in `NAGENT_PATHS` of `vis/plot_globals.py` (`lbf_2ego_2tm/{rotate,comedi}/paper`).

### Normalization bounds table

Per-task, per-heldout-teammate lower and upper bounds used for return normalization.

- Inputs: `results/<task>/best_heldout_returns.json` (see Evaluation protocol) and `evaluation/configs/global_heldout_settings.yaml`.
- Visualization: `python vis/appendix_figures/normalization_bounds_table.py`
- Output: `results/tables/normalization_bounds.tex`

### Heldout-set cross-play tables and heatmaps

Cross-play return matrix of the fixed heldout teammate set for each task (each heldout teammate paired with each other teammate's best response), which quantifies the diversity of the evaluation set.

- Inputs: the heldout teammates in `eval_teammates/` and their best responses from the Hugging Face dataset `jaxaht/eval-teammates-br` (about 3.5 GB per task, 74 GB in total), referenced by `evaluation/configs/global_heldout_xp_br.yaml`.
- Evaluation and tables: `SETS=heldout bash scripts/run_xp_matrix.sh`, which for each task runs
  ```bash
  python scripts/download_heldout_br.py --task <task>                 # -> heldout_br/
  python evaluation/run.py -cn heldout_xp_eval_set task=<task>        # -> results/figures/heldout_xp_tables/cache/
  python scripts/download_heldout_br.py --task <task> --cleanup       # remove the download
  ```
  and then `python vis/heldout_xp_tables.py` (`--tasks <task> ...` to restrict, `--recompute-cache` to re-evaluate). The heatmap figure is `python vis/appendix_figures/heldout_xp_heatmaps.py`.
- Outputs: `results/figures/heldout_xp_tables/<task>_xp_{raw,normalized,tidy}.csv` and `<task>_xp.pdf` per task, `results/figures/heldout_xp_tables/heldout_xp_tables.md` and `heldout_xp_diag_offdiag.md`; `results/figures/appendix/heldout_xp_all_tasks.pdf`.

### Training-regret curves

The confederate's training regret (`TrainRegret`, logged every open-ended iteration) for ROTATE on each task, averaged over seeds.

- Training: same ROTATE runs as the core comparison, logged to Weights & Biases (`logger.mode=online`).
- Visualization: `python vis/appendix_figures/train_regret_curves.py --fetch`, which reads the per-iteration metric through the wandb API and caches it in `results/figures/appendix/train_regret_series.pkl`; subsequent calls without `--fetch` plot from the cache. This figure requires your own wandb-logged ROTATE runs; the downloaded dataset does not include the per-iteration training metrics.
- Output: `results/figures/appendix/train_regret_curves.{pdf,png}`

### ROTATE teammate x best-response cross-play heatmaps

Cross-play matrix between the confederates generated across ROTATE's open-ended iterations (rows) and their co-trained best responses (columns) for LBF (30 iterations) and counter circuit (20 iterations). The diagonal is each confederate with its own best response; the ratio of diagonal to off-diagonal return measures how specialized each confederate's conventions are. Confederates whose policy collapsed to a constant action are dropped from both axes.

- Training: a ROTATE run per task saved with `local_logger.save_train_out=true` (`run_core.sh` default). The downloaded dataset contains only the final iteration, so this analysis requires locally trained ROTATE runs on `lbf` and `overcooked-v1/counter_circuit`.
- Cross-play config: `evaluation/configs/heldout_xp_rotate_lbf.yaml` and `evaluation/configs/heldout_xp_rotate_cc.yaml` (`ROTATE_XP_CONFIGS` in the launcher); point `rotate_run_path` at your run's `saved_train_run/`.
- Evaluation: `SETS=rotate bash scripts/run_xp_matrix.sh`, equivalent to
  ```bash
  python scripts/fast_xp_matrix.py --config evaluation/configs/heldout_xp_rotate_lbf.yaml --num-eps 64 --max-steps 128 --out results_xp/lbf/xp_matrix_raw.npz
  python scripts/fast_xp_matrix.py --config evaluation/configs/heldout_xp_rotate_cc.yaml --num-eps 64 --max-steps 400 --out results_xp/cc/xp_matrix_raw.npz
  python vis/plot_xp_matrix.py --npz results_xp/lbf/xp_matrix_raw.npz      # per-task heatmaps and xp_summary_stats.json
  python vis/plot_xp_matrix.py --npz results_xp/cc/xp_matrix_raw.npz
  ```
- Visualization:
  ```bash
  python vis/appendix_figures/rotate_xp_heatmaps.py --lbf_npz results_xp/lbf/xp_matrix_raw.npz \
      --cc_npz results_xp/cc/xp_matrix_raw.npz --drop_degenerate
  ```
- Output: `results/figures/appendix/xp_matrices_lbf_cc.{pdf,png}`; the diagonal / off-diagonal statistics quoted in the paper come from `results_xp/<name>/xp_figs/xp_summary_stats.json`, written by `vis/plot_xp_matrix.py`.

### Convention clusters (counter circuit)

Hierarchical clustering of ROTATE's counter circuit confederates by behavioral features extracted from rollouts (cosine distance, average linkage, number of clusters chosen by silhouette score), with an MDS embedding, the cluster assignment, and the dendrogram. Clustering is only reported for Overcooked.

- Training and cross-play config: as for the cross-play heatmaps above (a locally trained counter circuit ROTATE run with `local_logger.save_train_out=true`, and `evaluation/configs/heldout_xp_rotate_cc.yaml`).
- Feature extraction and clustering:
  ```bash
  python scripts/population_diversity/compute_population_diversity.py --env overcooked --variant counter_circuit \
      --rotate-teammates --rotate-pair-br --rotate-config evaluation/configs/heldout_xp_rotate_cc.yaml \
      --rotate-key overcooked-v1/counter_circuit --num-episodes 128 --output-dir results/pd_rotate_cc
  python scripts/convention_analysis/cluster_conventions.py \
      --features results/pd_rotate_cc/overcooked-counter_circuit_rotate_brpaired/features.csv --set-labels rotate \
      --k 7 --output-dir results/convention_clusters/cc_rotate
  python scripts/convention_analysis/plot_convention_clusters.py \
      --features results/pd_rotate_cc/overcooked-counter_circuit_rotate_brpaired/features.csv \
      --clusters results/convention_clusters/cc_rotate/clusters.csv \
      --title "Counter Circuit" --out results/convention_clusters/cc_rotate/clusters.pdf
  # optional: replay videos of each cluster's medoid confederate (indices from clusters.csv / cluster_summary.md)
  python scripts/convention_analysis/record_overcooked_medoid_replays.py --yaml evaluation/configs/heldout_xp_rotate_cc.yaml \
      --idx-list <medoid indices> --cluster-list <cluster ids> --name-list <names> \
      --num-eps 3 --seed 0 --variant counter_circuit --output-dir results/convention_clusters/cc_rotate/replays
  ```
  `compute_population_diversity.py` writes `features.csv`, `pd.json`, and PCA/heatmap PDFs into `results/pd_rotate_cc/overcooked-counter_circuit_rotate_brpaired/`; `cluster_conventions.py` writes `clusters.csv` and `cluster_summary.md`. These are the paths `vis/appendix_figures/cc_convention_cluster_figs.py` reads.
- Visualization: `python vis/appendix_figures/cc_convention_cluster_figs.py`
- Outputs: `results/figures/appendix/cc_rotate_{mds,clusters,dendrogram}.{pdf,png}`

### Best-response quality tables

Checks that the best responses co-trained inside ROTATE are close to independently trained best responses. For a subset of confederates, an independent PPO best response is trained from scratch against the frozen confederate for a matched budget (and, for counter circuit, at half the budget as a control), then compared with the co-trained best response.

- Training: a ROTATE run per task saved with `local_logger.save_train_out=true` (`run_core.sh` default); the run paths and the best-response PPO settings are in the `ENVS` dict of `scripts/train_independent_br.py` (keys `lbf` and `counter_circuit`), so point them at your own runs. The downloaded dataset does not contain the per-iteration confederates this check needs.
- Evaluation:
  ```bash
  OUT=results/br_quality
  # scan every confederate against its co-trained best response
  python scripts/train_independent_br.py --env-key lbf --seed 0 --scan-only --iters $(seq -s, 0 29) --num-eval-eps 128 --outdir $OUT
  python scripts/train_independent_br.py --env-key counter_circuit --seed 0 --scan-only --iters $(seq -s, 0 19) --num-eval-eps 64 --outdir $OUT
  # independent best responses (3 training seeds each) for the selected confederates; --timesteps overrides the matched budget
  python scripts/train_independent_br.py --env-key lbf --seed 0 --iters 0,5,10,13,25 --timesteps 1e7 --br-train-seeds 3 --num-eval-eps 128 --outdir $OUT
  python scripts/train_independent_br.py --env-key counter_circuit --seed 0 --iters 3,6,7,12,18 --timesteps 1.6e7 --br-train-seeds 3 --num-eval-eps 64 --outdir $OUT
  python scripts/train_independent_br.py --env-key counter_circuit --seed 0 --iters 3,6,7,12,18 --timesteps 8e6 --br-train-seeds 3 --num-eval-eps 64 --outdir $OUT --tag-suffix _half
  # counter circuit, lower learning rate variant
  python scripts/train_independent_br.py --env-key counter_circuit --seed 0 --iters 3,6,7,12,18 --timesteps 1.6e7 --br-train-seeds 3 --num-eval-eps 64 --outdir $OUT \
      --br-ppo-override '{"LR":1e-5,"CLIP_EPS":0.5,"ENT_COEF":0.03}' --tag-suffix _lowlr
  ```
  Confederates whose policy collapsed to a constant action (identified by the scan) are excluded from the `--iters` list.
- Outputs: `results/br_quality/indep_br_results_<tag>.{json,csv}`. There is no table-generating script; the numbers in the paper's best-response quality tables are read directly from these files.
