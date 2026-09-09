# Experiment launchers

All scripts live in `scripts/`, are run from the repo root with `PYTHONPATH=$PWD`, and share
`scripts/_common.sh` (task list, `run()` wrapper, `latest_run_dir()`). Every script honours
`DRY_RUN=1` (echo commands only), `LABEL` (default `paper`), and `TASKS` where a task loop
applies. Every training command passes `local_logger.save_eval_out=true logger.log_eval_out=true
logger.log_train_out=false`; `run_core.sh` additionally keeps `local_logger.save_train_out=true`
because its checkpoints feed the ego-vs-population ablation, the human-proxy eval and the XP
matrices. Outputs land in `results/<task>/<alg>/<label>/<timestamp>/` (hydra
`run.dir` in `*/configs/hydra/hydra_simple.yaml`).

**run_core.sh** — ROTATE, Minimax (`open_ended_minimax`), COLE, PAIRED via
`open_ended_training/run.py` and FCP, BRDiv, CoMeDi via `teammate_generation/run.py`, on the six
paper tasks. Seeds come from `algorithm.TRAIN_SEED` split over `algorithm.NUM_SEEDS` (one PRNG
key, vmapped), so a 6-seed run cannot reproduce two 3-seed runs bit-for-bit. `SEED_MODE=single`
(default) launches one `NUM_SEEDS=6` run per (method, task) with `TRAIN_SEED=20374`;
`SEED_MODE=split` launches the two 3-seed batches actually used for the paper (`TRAIN_SEED`
20374 and 194857, labels `paper` and `paper_seeds2`). For the `teammate_generation` methods the
ego stage is seeded separately (`algorithm.ego_train_algorithm.TRAIN_SEED`), and the launcher
sets it to the same value. `METHODS`, `TASKS`, `SAVE_TRAIN_OUT` are overridable.

**run_ablations.sh** — `ARMS` selects among `treg` (`CONF_OBJ_TYPE=traj_regret LAMBDA_2=0`,
label `paper:treg`), `treg_lambda` (`LAMBDA_2 = LAMBDA_1 + LAMBDA_2` of the task's committed
`rotate/<task>.yaml`, read with awk, label `paper:treg_lambda`), `mixed_play`
(`rotate_with_mixed_play/<task>`; `COMEDI_ALPHA/BETA` are already per-task in those configs so
no `+algorithm.` override is passed — hydra would reject `+` on an existing key), `without_pop`
(`rotate_without_pop/<task>`), and `ego_vs_pop` (`ego_agent_training/run.py algorithm=ppo_ego/<task>`
with `algorithm.partner_agent.path=results/<task>/rotate/<LABEL>/<timestamp>/saved_train_run/`;
newest timestamp by default, `ROTATE_RUN=<dir>` to pin one). 3 seeds, `TRAIN_SEED=20374`,
`save_train_out=false`.

**run_lambda_sweep.sh** — replaces `open_ended_training/sweep_lambda.sh`. One task
(`TASK`), grid `LAMBDAS` x `LAMBDAS_2` (default `0 1 2 3 4` both), `NUM_SEEDS=3`, shortened
`NUM_OPEN_ENDED_ITERS` (per-task defaults lbf 8, cramped_room 18, asymm_advantages 15,
counter_circuit 10, coord_ring 10, forced_coord 15; override with `ITERS`). Labels are
`gae_ps_regret_ts_weighted_lambda_sweep/lambda1-<l1>_lambda2-<l2>`, the layout
`vis/plot_globals.py:BENCHMARK_LAMBDA_SWEEP_PATHS` and `vis/plot_returns_heatmap.py` read.

**run_partial_obs.sh** — the grounded-belief pipeline, `STEPS` in
order: `ippo` (7 IPPO self-play teams on lbf-fov-2, `logger.mode=disabled`, label
`belief_data_teams`), `belief` (`scripts/belief_model/train_belief.py --data ippo --ippo_seeds
0,1,2,3,4`, saving to the path the `lbf-fov-2-grounded` task config expects), `rotate`
(recurrent ROTATE, `rotate/lbf-fov-2`), `rotate_grounded` (`rotate/lbf-fov-2-grounded`, MLP
agents on belief-augmented obs), `comedi` (recurrent CoMeDi, `comedi/lbf-fov-2`). 3 seeds.
Table via `vis/single_task_table.py --task lbf-fov-2`.

**run_nagent.sh** — ROTATE (`rotate/lbf_2ego_2tm`) and CoMeDi (`comedi/lbf_2ego_2tm`) on the
4-agent LBF task with two ego agents (`task.EGO_INDICES=[0,1]` in the task config). 3 seeds.

**run_human_proxy.sh** — `evaluation/run.py --config-name human_proxy_eval task=overcooked-v1/<layout>`
for the five layouts, then `vis/human_proxy_table.py --save_dir results/tables`. The ego
checkpoints are the `ego_set` entries of `evaluation/configs/human_proxy_eval.yaml`.

**run_xp_matrix.sh** — `SETS=heldout`: per task, `scripts/download_heldout_br.py --task`,
`evaluation/run.py -cn heldout_xp_eval_set task=<task>`, `--cleanup`, then
`vis/heldout_xp_tables.py`. `SETS=rotate`: `scripts/fast_xp_matrix.py --config <cfg> --num-eps 64
--out results_xp/<name>/xp_matrix_raw.npz` for each name in `ROTATE_XP_CONFIGS` (default
`heldout_xp_rotate_lbf heldout_xp_rotate_cc`; `--max-steps 400` for non-lbf), followed by
`vis/plot_xp_matrix.py --npz`.

**download_results.py** — fetches the paper results and evaluation teammates from the
HuggingFace dataset `carolinewang01/rotate` into `results/` and `eval_teammates/`
(`--no-checkpoints`, `--task <task>` to restrict). `vis/make_paper_plots.sh` regenerates the
figures from that download; see `docs/reproducibility.md` for the per-figure recipes.
