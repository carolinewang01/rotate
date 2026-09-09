"""Fast ROTATE teammate x BR cross-play matrix.

The generic evaluation/generate_xp_matrix.py double-loops in Python and calls
run_episodes (which builds a fresh jax.jit every call), so all 30x30=900 pairs
recompile -> ~9s/pair -> ~135 min. Here we compile ONCE: for each teammate row we
jax.vmap run_episodes over the 30 stacked BR params (in_axes over agent_1_param),
so the jitted function is reused across all rows. Runs in a couple of minutes.

Loads teammates (final_params_conf) and BRs (final_params_br) via the same config
machinery as heldout_xp_rotate_lbf.yaml. Writes xp_matrix_raw.npz in the exact
format vis/plot_xp_matrix.py consumes (row_names, col_names, metric_names, and one
(num_teammates, num_brs, num_eps) array per metric).

Usage:
  PYTHONPATH=$PWD python scripts/fast_xp_matrix.py \
      --config heldout_xp_rotate_lbf --num-eps 64 --out <dir>/xp_matrix_raw.npz
"""
import argparse
import os
import sys

import jax
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hydra import initialize_config_dir, compose
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.heldout_evaluator import load_heldout_set
from common.run_episodes import run_episodes
from common.plot_utils import get_metric_names
from common.tree_utils import tree_stack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="heldout_xp_rotate_lbf")
    ap.add_argument("--num-eps", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=128)
    ap.add_argument("--eval-seed", type=int, default=34957)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_dir = os.path.join(REPO_ROOT, "evaluation", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=args.config)

    env = LogWrapper(make_env(cfg["ENV_NAME"], cfg["ENV_KWARGS"]))
    task = cfg["TASK_NAME"]
    rng = jax.random.PRNGKey(args.eval_seed)
    rng, r1, r2 = jax.random.split(rng, 3)

    heldout = load_heldout_set(cfg["heldout_set"][task], env, task, cfg["ENV_KWARGS"], r1)
    brs = load_heldout_set(cfg["best_response_set"][task], env, task, cfg["ENV_KWARGS"], r2)
    tm_names = list(heldout.keys())
    br_names = list(brs.keys())
    tm_vals = list(heldout.values())
    br_vals = list(brs.values())

    # All teammates share one policy object; all BRs share one policy object
    # (each set comes from a single config entry expanded over idx_list).
    tm_policy = tm_vals[0][0]
    br_policy = br_vals[0][0]
    tm_test = tm_vals[0][2]
    br_test = br_vals[0][2]

    # Stack the 30 BR params along a new leading axis -> vmap target.
    br_param_stack = tree_stack([bv[1] for bv in br_vals])

    metric_names = list(get_metric_names(cfg["ENV_NAME"]))

    def eval_one(tm_param, br_param, key):
        return run_episodes(
            key, env,
            agent_0_param=tm_param, agent_0_policy=tm_policy,
            agent_1_param=br_param, agent_1_policy=br_policy,
            max_episode_steps=args.max_steps, num_eps=args.num_eps,
            agent_0_test_mode=tm_test, agent_1_test_mode=br_test,
        )

    # Compile ONCE: vmap over the 30 BRs (agent_1_param axis 0). Reused every row.
    eval_row = jax.jit(jax.vmap(eval_one, in_axes=(None, 0, None)))

    rows = []
    for i, tv in enumerate(tm_vals):
        tm_param = tv[1]
        out = eval_row(tm_param, br_param_stack, rng)  # leaves: (num_br, num_eps, num_agents)
        jax.block_until_ready(out)
        rows.append(out)
        print(f"row {i+1}/{len(tm_vals)} ({tm_names[i]}) done", flush=True)

    stacked = tree_stack(rows)  # leaves: (num_tm, num_br, num_eps, num_agents)

    arrays = {}
    for m in metric_names:
        data = np.asarray(stacked[m]).mean(axis=-1)  # mean over agents-per-env -> (tm, br, eps)
        arrays[m] = data

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        row_names=np.array(tm_names, dtype=object),
        col_names=np.array(br_names, dtype=object),
        metric_names=np.array(metric_names, dtype=object),
        **arrays,
    )
    print(f"Saved {args.out}  shapes: " + ", ".join(f"{m}={arrays[m].shape}" for m in metric_names))


if __name__ == "__main__":
    main()
