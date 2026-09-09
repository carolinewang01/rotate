# Changelog

## 9/8/26

This release updates the ROTATE algorithm, the experiment launchers, and the published results. The paper results correspond to the code and hyperparameters in this release; see `docs/reproducibility.md` for how to regenerate every figure and table.

**Algorithm**

- Confederate objective: ROTATE trains the confederate with a timestep-weighted per-state regret objective (`CONF_OBJ_TYPE: gae_ps_regret_ts_weighted`, the default). Two weights control the best-response return terms: `LAMBDA_1` for the cross-play term and `LAMBDA_2` for the self-play term. The per-trajectory objective remains available as `CONF_OBJ_TYPE: traj_regret` (single weight, `LAMBDA_2`).
- In-loop metrics: heldout evaluation inside the open-ended loop logs scalar summaries, and each iteration logs `TrainRegret`, the confederate's regret estimated on training rollouts. Progress is printed per iteration.
- Smaller outputs: by default a run saves only its final checkpoints and `heldout_eval_metrics/`. Set `local_logger.save_train_out=true` to keep the full population for later analysis (cross-play matrices, convention clustering, best-response quality).
- Recurrent teammates: S5 confederates and population members are opt-in via `PARTNER_ACTOR_TYPE: s5` (ROTATE) and `ACTOR_TYPE: s5` (CoMeDi); the MLP teammate remains the default.
- N-agent training: tasks can declare several ego slots with `EGO_INDICES` (see `lbf_2ego_2tm`, 2 ego agents and 2 teammates), with a matching n-agent heldout evaluation.
- Grounded belief for partial observability: the `lbf-fov-2-grounded` task augments the ego observation with the output of a belief model trained on self-play data (`scripts/belief_model/`), letting an MLP ego agent train under partial observability.

**Scripts**

The `scripts/` directory holds one launcher per experiment group, all writing runs under `label=paper`:

```
scripts/run_core.sh          all methods x six tasks (core comparison and appendix comparisons)
scripts/run_ablations.sh     objective, mixed-play, and population ablations
scripts/run_lambda_sweep.sh  lambda sensitivity grids, including the sabotage matrix game
scripts/run_partial_obs.sh   IPPO data, belief model, and ROTATE/CoMeDi on lbf-fov-2
scripts/run_nagent.sh        ROTATE and CoMeDi on lbf_2ego_2tm
scripts/run_human_proxy.sh   human proxy evaluation on the five Overcooked layouts
scripts/run_xp_matrix.sh     confederate x best-response cross-play matrices
scripts/download_results.py  fetch the paper runs and eval teammates from Hugging Face
```

Analysis tooling lives alongside: `scripts/belief_model/`, `scripts/population_diversity/`, `scripts/convention_analysis/`, `scripts/sabotage_analysis/`, `scripts/train_independent_br.py`, `scripts/fast_xp_matrix.py`, `scripts/download_heldout_br.py`, and `scripts/manage_configs/report_timesteps.py` (prints the timestep budget of every config).

**Results dataset**

The evaluated runs behind every figure and table are published as the Hugging Face dataset [`carolinewang01/rotate`](https://huggingface.co/datasets/carolinewang01/rotate). `python scripts/download_results.py` places them under `results/<task>/<method>/paper/<run>/` together with `eval_teammates/`, after which the commands in `vis/` regenerate the corresponding figures without retraining. Each run ships its `.hydra/config.yaml`, `run.log`, `heldout_eval_metrics/`, and pruned final checkpoints; analyses that need the full per-iteration population require a locally trained run (see `docs/reproducibility.md`).
