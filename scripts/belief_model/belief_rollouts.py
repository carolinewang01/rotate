"""Rollout collection + shared config for LBF belief-model training.

train_belief.py collects trajectories from a partially observable LBF env
(random-policy or driven by trained IPPO teams), with ground-truth
hidden-state targets from envs.lbf.get_unmasked_obs.

Ported from the grounded-belief codebase (Johnny Liu).
"""

import jax
import jax.numpy as jnp

from envs.lbf import get_unmasked_obs


# 7x7 grid, 3 foods, 2 agents. Obs = 15 ints
# (3 foods + self + teammate, each (row, col, level)).
LBF_BELIEF_CONFIG = dict(
    env_name="lbf-fov-2",
    obs_dim=15,
    num_components=15,
    num_food=3,
    num_agents=2,
    fov=2,
    grid_size=7,
    # Categorical vocab per component: local coords are in [-8, 17] after
    # offsetting, so 26 categories with value_offset 8.
    vocab_size=26,
    value_offset=8,
    encoder_hidden=512,
    decoder_hidden=512,
    rollout_length=128,
    component_names=[
        "food0_row", "food0_col", "food0_lvl",
        "food1_row", "food1_col", "food1_lvl",
        "food2_row", "food2_col", "food2_lvl",
        "self_row",  "self_col",  "self_lvl",
        "mate_row",  "mate_col",  "mate_lvl",
    ],
)


def get_lbf_belief_config(env_name):
    """LBF belief config for an env variant (lbf-fov-2, ...)."""
    assert env_name.startswith("lbf-fov-"), f"Unsupported env: {env_name}"
    cfg = dict(LBF_BELIEF_CONFIG)
    cfg["env_name"] = env_name
    cfg["fov"] = int(env_name.rsplit("-", 1)[1])
    return cfg


def collect_lbf_rollouts(env, rng, num_rollouts, rollout_length,
                         num_food=3, fov=3, grid_size=7):
    """Collect 2-agent LBF trajectories with uniform-random actions.

    Returns:
        obs: (num_rollouts * 2, rollout_length, obs_dim) — both agents'
            partial observations, stacked as separate trajectories
        targets: (num_rollouts * 2, rollout_length, num_components) —
            ground-truth unmasked observations (integer component values)
    """
    num_actions = env.action_space("agent_0").n

    def _single_rollout(rng):
        rng, reset_rng = jax.random.split(rng)
        obs, state = env.reset(reset_rng)

        def _step(carry, _):
            obs, state, rng = carry
            rng, act_rng, step_rng = jax.random.split(rng, 3)
            actions = {f"agent_{i}": jax.random.randint(jax.random.fold_in(act_rng, i), (), 0, num_actions)
                       for i in range(2)}
            obs_0, obs_1 = obs["agent_0"], obs["agent_1"]
            tgt_0 = get_unmasked_obs(obs_0, state, 0, num_food, 2, fov, grid_size)
            tgt_1 = get_unmasked_obs(obs_1, state, 1, num_food, 2, fov, grid_size)
            next_obs, next_state, reward, done, info = env.step(step_rng, state, actions)
            return (next_obs, next_state, rng), (obs_0, obs_1, tgt_0, tgt_1)

        _, (o0, o1, t0, t1) = jax.lax.scan(_step, (obs, state, rng), None, length=rollout_length)
        return jnp.stack([o0, o1], 0), jnp.stack([t0, t1], 0)

    rngs = jax.random.split(rng, num_rollouts)
    all_obs, all_tgt = jax.vmap(_single_rollout)(rngs)
    obs_dim = all_obs.shape[-1]
    target_dim = all_tgt.shape[-1]
    return (all_obs.reshape(-1, rollout_length, obs_dim),
            all_tgt.reshape(-1, rollout_length, target_dim))


def collect_lbf_rollouts_with_policy(env, policy, team_params, rng, num_rollouts,
                                     rollout_length, num_food=3, fov=3, grid_size=7):
    """Collect 2-agent LBF trajectories where both agents are driven by a
    trained policy (one team; call once per team to mix teams).

    Args:
        policy: an AgentPolicy (e.g. S5ActorCriticPolicy); actions are sampled.
        team_params: params for one team (both agents share params, as in IPPO).
    Returns:
        obs, targets: as collect_lbf_rollouts.
    """
    def _single_rollout(rng):
        rng, reset_rng = jax.random.split(rng)
        obs, state = env.reset(reset_rng)
        h0 = policy.init_hstate(1)
        h1 = policy.init_hstate(1)
        d0 = jnp.zeros((1, 1), dtype=bool)
        d1 = jnp.zeros((1, 1), dtype=bool)

        def _step(carry, _):
            obs, state, rng, h0, h1, d0, d1 = carry
            rng, a0_rng, a1_rng, step_rng = jax.random.split(rng, 4)
            avail = env.get_avail_actions(state)
            obs_0, obs_1 = obs["agent_0"], obs["agent_1"]
            tgt_0 = get_unmasked_obs(obs_0, state, 0, num_food, 2, fov, grid_size)
            tgt_1 = get_unmasked_obs(obs_1, state, 1, num_food, 2, fov, grid_size)

            act_0, h0_next = policy.get_action(
                params=team_params, obs=obs_0.reshape(1, 1, -1), done=d0,
                avail_actions=avail["agent_0"].astype(jnp.float32),
                hstate=h0, rng=a0_rng)
            act_1, h1_next = policy.get_action(
                params=team_params, obs=obs_1.reshape(1, 1, -1), done=d1,
                avail_actions=avail["agent_1"].astype(jnp.float32),
                hstate=h1, rng=a1_rng)
            actions = {"agent_0": act_0.squeeze(), "agent_1": act_1.squeeze()}
            next_obs, next_state, reward, done, info = env.step(step_rng, state, actions)
            d0_next = done["agent_0"].reshape(1, 1)
            d1_next = done["agent_1"].reshape(1, 1)
            return (next_obs, next_state, rng, h0_next, h1_next, d0_next, d1_next), \
                   (obs_0, obs_1, tgt_0, tgt_1)

        _, (o0, o1, t0, t1) = jax.lax.scan(
            _step, (obs, state, rng, h0, h1, d0, d1), None, length=rollout_length)
        return jnp.stack([o0, o1], 0), jnp.stack([t0, t1], 0)

    rngs = jax.random.split(rng, num_rollouts)
    all_obs, all_tgt = jax.vmap(_single_rollout)(rngs)
    obs_dim = all_obs.shape[-1]
    target_dim = all_tgt.shape[-1]
    return (all_obs.reshape(-1, rollout_length, obs_dim),
            all_tgt.reshape(-1, rollout_length, target_dim))


def load_ippo_teams(ippo_run_path, env, seeds=None):
    """Load per-seed team params + the policy object from a marl/ippo.py run.

    Args:
        ippo_run_path: run dir containing saved_train_run and .hydra/config.yaml
        seeds: optional list of seed indices to keep (default: all)
    Returns:
        policy, [team_params for each selected seed]
    """
    import os
    import yaml
    from common.save_load_utils import load_train_run
    from agents.initialize_agents import initialize_s5_agent, initialize_mlp_agent

    with open(os.path.join(ippo_run_path, ".hydra", "config.yaml")) as f:
        cfg = yaml.safe_load(f)["algorithm"]

    out = load_train_run(os.path.join(ippo_run_path, "saved_train_run"))
    final_params = out["final_params"]
    num_seeds = jax.tree.leaves(final_params)[0].shape[0]
    seeds = list(range(num_seeds)) if seeds is None else seeds

    rng = jax.random.PRNGKey(0)
    if cfg.get("ACTOR_TYPE", "mlp") == "s5":
        policy, _ = initialize_s5_agent(cfg, env, rng)
    else:
        policy, _ = initialize_mlp_agent(cfg, env, rng)

    team_params_list = [jax.tree.map(lambda x: x[s], final_params) for s in seeds]
    return policy, team_params_list


def extract_all_probs(extract_fn, obs_data, chunk_size=100, cat_slice=None):
    """Extract belief probabilities for all trajectories, processing in chunks.

    Args:
        extract_fn: JIT-compiled function obs_seq -> probs (N, T, C, V)
        obs_data: (N, seq_len, obs_dim)
        cat_slice: optional (start, end) to slice the vocab dim on device
    Returns:
        all_probs: (N, seq_len, num_components, vocab_size)
    """
    chunks = []
    for i in range(0, obs_data.shape[0], chunk_size):
        probs = extract_fn(obs_data[i:i + chunk_size])
        if cat_slice is not None:
            probs = probs[..., cat_slice[0]:cat_slice[1]]
        chunks.append(probs)
    return jnp.concatenate(chunks, axis=0)
