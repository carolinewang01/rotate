'''N-agent heldout evaluation for N-agent ROTATE.

For each heldout partner type, we deploy k = len(teammate_indices) copies of the partner
into the environment and evaluate the ego agents (n = len(ego_indices) slots).

Usage is identical to heldout_eval.eval_2d_egos_vs_heldouts, but with an additional
`ego_indices` / `teammate_indices` argument.
'''
import logging
import time
from functools import partial

import jax
import numpy as np

from common.n_agent_utils import get_ego_teammate_indices, augment_all_obs, augment_done, split_actions
from common.tree_utils import tree_stack
from common.stat_utils import compute_aggregate_stat_and_ci, compute_aggregate_stat_and_ci_per_task
from evaluation.heldout_evaluator import load_heldout_set, normalize_metrics, \
    wrap_heldout_agents_for_augmented_obs
from envs import make_env
from envs.log_wrapper import LogWrapper

log = logging.getLogger(__name__)


# TODO: figure out why we need this wrapper function
def run_n_agent_heldout_episodes(rng, env,
                                  ego_policy, ego_param,
                                  heldout_policy, heldout_param,
                                  ego_indices, teammate_indices,
                                  max_episode_steps, num_eps):
    '''Run `num_eps` episodes where ego_indices slots use ego_policy and
    teammate_indices slots use heldout_policy.  Returns the last
    episode info dict (same format as run_episodes / run_n_agent_episodes).

    heldout_param: can be None for heuristic-only policies.
    '''
    from common.run_n_agent_episodes import run_n_agent_episodes
    return run_n_agent_episodes(
        rng=rng, env=env,
        ego_policy=ego_policy, ego_param=ego_param,
        teammate_policy=heldout_policy, teammate_param=heldout_param,
        ego_indices=ego_indices, teammate_indices=teammate_indices,
        max_episode_steps=max_episode_steps, num_eps=num_eps,
    )


# ---------------------------------------------------------------------------
# Outer evaluation loop (mirrors eval_2d_egos_vs_heldouts)
# ---------------------------------------------------------------------------

def eval_n_agent_2d_egos_vs_heldouts(config, env, rng,
                                      num_episodes,
                                      ego_policy, ego_params,
                                      heldout_agent_list,
                                      ego_indices, teammate_indices,
                                      ego_test_mode=False):
    '''Evaluate all ego agents against all heldout partners.

    ego_params: pytree of shape (num_seeds, num_oel_iters, ...)
    heldout_agent_list: list of (policy, params, test_mode, performance_bounds)
    ego_indices / teammate_indices: list of int agent slot indices
    '''
    num_ego_seeds, num_ego_iters = jax.tree.leaves(ego_params)[0].shape[:2]
    tot_ego_agents = num_ego_seeds * num_ego_iters
    num_partner_total = len(heldout_agent_list)
    max_episode_steps = config['global_heldout_settings']['MAX_EPISODE_STEPS']

    def _eval_one(rng_for_ego, single_ego_params, heldout_params, heldout_policy):
        return run_n_agent_heldout_episodes(
            rng=rng_for_ego, env=env,
            ego_policy=ego_policy, ego_param=single_ego_params,
            heldout_policy=heldout_policy, heldout_param=heldout_params,
            ego_indices=ego_indices, teammate_indices=teammate_indices,
            max_episode_steps=max_episode_steps, num_eps=num_episodes,
        )

    all_metrics_for_partners = []
    partner_rngs = jax.random.split(rng, num_partner_total)
    start_time = time.time()

    for partner_idx in range(num_partner_total):
        heldout_policy, heldout_params, heldout_test_mode, heldout_performance_bounds = heldout_agent_list[partner_idx]
        ego_rngs = jax.random.split(partner_rngs[partner_idx], tot_ego_agents)
        ego_rngs = ego_rngs.reshape(num_ego_seeds, num_ego_iters, 2)

        func_to_vmap = partial(_eval_one,
                               heldout_params=heldout_params,
                               heldout_policy=heldout_policy)

        vmap_over_iters = jax.vmap(func_to_vmap, in_axes=(0, 0))
        vmap_over_seeds_and_iters = jax.vmap(vmap_over_iters, in_axes=(0, 0))

        results_for_this_partner = vmap_over_seeds_and_iters(ego_rngs, ego_params)

        if config['global_heldout_settings']['NORMALIZE_RETURNS']:
            if heldout_performance_bounds is not None:
                results_for_this_partner = normalize_metrics(results_for_this_partner, heldout_performance_bounds)
            else:
                log.warning(f'No performance bounds for partner {partner_idx}; skipping normalization.')
        all_metrics_for_partners.append(results_for_this_partner)

    elapsed = time.time() - start_time
    log.info(f'N-agent heldout eval loop took {elapsed:.2f}s')

    # Shape: (num_partners, num_seeds, num_oel_iters, num_episodes, ...)
    final_metrics = tree_stack(all_metrics_for_partners)
    # Transpose to (num_seeds, num_oel_iters, num_partners, num_episodes, ...)
    final_metrics = jax.tree.map(lambda x: x.transpose(1, 2, 0, 3, 4), final_metrics)
    return final_metrics


# ---------------------------------------------------------------------------
# Top-level entry point (mirrors run_heldout_evaluation)
# ---------------------------------------------------------------------------

def run_n_agent_heldout_evaluation(config, ego_policy, ego_params, init_ego_params,
                                    ego_as_2d=False, ego_test_mode=False):
    '''Run N-agent heldout evaluation.

    Mirrors evaluation.heldout_eval.run_heldout_evaluation but dispatches to
    eval_n_agent_2d_egos_vs_heldouts.
    '''
    log.info('Running N-agent heldout evaluation...')
    env = make_env(config['ENV_NAME'], config['ENV_KWARGS'])
    env = LogWrapper(env)

    ego_indices, teammate_indices = get_ego_teammate_indices(config['algorithm'], env)

    rng = jax.random.PRNGKey(config['global_heldout_settings']['EVAL_SEED'])
    rng, heldout_init_rng, eval_rng = jax.random.split(rng, 3)

    if ego_as_2d:
        num_seeds, num_oel_iters = jax.tree.leaves(ego_params)[0].shape[:2]
        ego_names = [f'ego (seed={i}, iter={j})' for i in range(num_seeds) for j in range(num_oel_iters)]
    else:
        # Flatten to 1D seeds, then add a dummy iter dim so eval_n_agent_2d_egos_vs_heldouts
        # receives the expected (num_ego, 1, ...) shape for its nested vmap.
        ego_params = jax.tree.map(lambda x, y: x.reshape((-1,) + y.shape), ego_params, init_ego_params)
        ego_params = jax.tree.map(lambda x: x[:, None], ego_params)  # (N, 1, ...)
        num_ego_agents = jax.tree.leaves(ego_params)[0].shape[0]
        ego_names = [f'ego ({i})' for i in range(num_ego_agents)]

    heldout_cfg = config['heldout_set'][config['TASK_NAME']]
    heldout_agents = load_heldout_set(heldout_cfg, env, config['TASK_NAME'], config['ENV_KWARGS'], heldout_init_rng)
    # Envs with belief-augmented obs expose base_obs_dim; heldout agents were
    # built for the base env, so truncate their obs and unwrap the env state.
    base_obs_dim = getattr(env, 'base_obs_dim', None)
    if base_obs_dim is not None:
        heldout_agents = wrap_heldout_agents_for_augmented_obs(heldout_agents, base_obs_dim)
    heldout_agent_list = list(heldout_agents.values())
    heldout_names = list(heldout_agents.keys())

    eval_metrics = eval_n_agent_2d_egos_vs_heldouts(
        config=config, env=env, rng=eval_rng,
        num_episodes=config['global_heldout_settings']['NUM_EVAL_EPISODES'],
        ego_policy=ego_policy, ego_params=ego_params,
        heldout_agent_list=heldout_agent_list,
        ego_indices=ego_indices, teammate_indices=teammate_indices,
        ego_test_mode=ego_test_mode,
    )
    return eval_metrics, ego_names, heldout_names
