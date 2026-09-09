'''N-agent implementation of the CoMeDi teammate generation algorithm (Sarkar et al. NeurIPS 2023)
https://openreview.net/forum?id=MljeRycu9s

Command to run CoMeDi only on LBF: 
python teammate_generation/run.py algorithm=comedi/lbf task=lbf label=test_comedi run_heldout_eval=false train_ego=false

Recurrence: set ACTOR_TYPE: s5 in the algorithm config to train S5 recurrent
confederate/BR policies (opt-in partial-observability support). With the default
ACTOR_TYPE: mlp, the non-recurrent path is byte-for-byte identical to before.
'''
from functools import partial
import logging
import shutil
import time
from tqdm import tqdm
from typing import NamedTuple

from flax.training.train_state import TrainState
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb

from agents.agent_interface import ActorWithConditionalCriticPolicy, S5ActorWithConditionalCriticPolicy
from agents.initialize_agents import initialize_actor_with_conditional_critic, \
    initialize_s5_actor_with_conditional_critic
from agents.population_interface import AgentPopulation
from agents.population_buffer import BufferedPopulation
from common.live_log_utils import make_live_log_callback
from common.save_load_utils import save_train_run
from common.plot_utils import get_metric_names
from common.n_agent_utils import (
    get_ego_teammate_indices, augment_all_obs, augment_done, split_actions
)
from common.run_n_agent_episodes import run_n_agent_episodes
from envs import make_env
from envs.log_wrapper import LogWrapper, LogEnvState
from marl.ippo import make_train as make_ppo_train
from marl.ppo_utils import Transition, unbatchify, _create_minibatches

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class ResetTransition(NamedTuple):
    '''Stores extra information for resetting agents to a point in some trajectory.'''
    env_state: LogEnvState
    conf_obs: jnp.ndarray
    partner_obs: jnp.ndarray
    conf_done: jnp.ndarray
    partner_done: jnp.ndarray
    conf_hstate: jnp.ndarray
    partner_hstate: jnp.ndarray

def _compute_num_updates(config):
    selection_steps = config["PARTNER_POP_SIZE"] * config["NUM_ARGMAX_ROLLOUT_EPS"] * config["ROLLOUT_LENGTH"] // 2
    training_steps = 4 * config["ROLLOUT_LENGTH"] * config["NUM_ENVS"]
    return int(config["TOTAL_TIMESTEPS_PER_ITERATION"] // (selection_steps + training_steps))

def train_comedi_partners(train_rng, env, config, logger=None, progress_callback=None):
    num_agents = env.num_agents

    # Split agents into ego (XP partner) and confederate (trained by CoMeDi) groups
    ego_indices, conf_indices = get_ego_teammate_indices(config, env)
    n_ego = len(ego_indices)
    n_conf = len(conf_indices)

    # Augmented obs includes a one-hot agent-ID vector if EGO_INDICES is explicitly provided
    raw_obs_dim = env.observation_space(env.agents[0]).shape[0]
    augment_obs = config.get("EGO_INDICES") is not None
    aug_obs_dim = raw_obs_dim + num_agents if augment_obs else raw_obs_dim

    # Architecture of the confederate/BR conditional-critic policies.
    actor_type = config.get("ACTOR_TYPE", "mlp")
    assert actor_type in ("mlp", "s5"), \
        f"ACTOR_TYPE must be one of ('mlp', 's5'), got '{actor_type}'"
    recurrent = actor_type == "s5"

    # Define 4 types of rollouts: SP, XP, MP, MP2
    config["NUM_GAME_AGENTS"] = num_agents
    config["NUM_ACTORS"] = num_agents * config["NUM_ENVS"]
    config["NUM_CONTROLLED_ACTORS"] = n_ego * config["NUM_ENVS"]
    config["NUM_UNCONTROLLED_ACTORS"] = n_conf * config["NUM_ENVS"]

    # Compute numbber of updates PER outermost iteration
    # Calculate timesteps per update
    # 1. Overhead from population selection rollouts
    # We divide by 2 to correct for the following: in Jax, this implementation uses a vmap over
    # PARTNER_POP_SIZE to evaluate the agent generated at each outermost iteration against all
    # previously generated agents for ease, but a non-Jax implementation would only need to evaluate
    # against *previously* generated agents.
    selection_steps = config["PARTNER_POP_SIZE"] * config["NUM_ARGMAX_ROLLOUT_EPS"] * config["ROLLOUT_LENGTH"] // 2
    # 2. Training rollouts: 4 distinct rollout phases (SP, XP, MP, MP2) each using NUM_ENVS
    training_steps = 4 * config["ROLLOUT_LENGTH"] * config["NUM_ENVS"]

    steps_per_update = selection_steps + training_steps
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS_PER_ITERATION"] // steps_per_update)

    def make_comedi_agents(config):
        def linear_schedule(count):
            frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
            return config["LR"] * frac
        
        def train_init_ippo_partners(config, partner_rng, env):
            '''
            Train a pool IPPO agents w/parameter sharing.
            Returns out, a dictionary of the model checkpoints, final parameters, and metrics.
            '''
            # POP_SIZE is referenced throughout the CoMeDi training loops
            config["POP_SIZE"] = config["PARTNER_POP_SIZE"]
            # Use a local copy for warmup-specific overrides to avoid
            # mutating the shared config (ACTOR_TYPE, TOTAL_TIMESTEPS, obs augmentation)
            warmup_config = dict(config)
            warmup_config["TOTAL_TIMESTEPS"] = config["TOTAL_TIMESTEPS_PER_ITERATION"]
            warmup_config["ACTOR_TYPE"] = (
                "pseudo_s5_actor_with_conditional_critic" if recurrent
                else "pseudo_actor_with_conditional_critic")
            warmup_config["OBS_DIM_OVERRIDE"] = aug_obs_dim   # network input = aug obs dim
            warmup_config["AUGMENT_OBS_WITH_ID"] = augment_obs  # conditionally augment raw obs with agent id before feeding policy
            warmup_config["NUM_GAME_AGENTS"] = num_agents      # one-hot size
            out = make_ppo_train(warmup_config, env, logger)(partner_rng)
            return out
        
        def train(rng):
            # Start by training a single PPO agent via self-play
            rng, init_ppo_rng, init_conf_rng = jax.random.split(rng, 3)

            init_ppo_partner = train_init_ippo_partners(config, init_ppo_rng, env)

            # Initialize a population buffer
            init_conditional_critic = (
                initialize_s5_actor_with_conditional_critic if recurrent
                else initialize_actor_with_conditional_critic)
            dummy_policy, dummy_init_params = init_conditional_critic(
                config, env, init_conf_rng, obs_dim_override=aug_obs_dim
            )
            partner_population = BufferedPopulation(
                max_pop_size=config["PARTNER_POP_SIZE"],
                policy_cls=dummy_policy,
            )
            
            population_buffer = partner_population.reset_buffer(dummy_init_params)
            # Seed the buffer with the IPPO pre-trained partner (now trained with aug obs).
            population_buffer = partner_population.add_agent(population_buffer, init_ppo_partner["final_params"])

            def add_conf_policy(pop_buffer, func_input):
                num_existing_agents, rng = func_input
                rng, init_conf_rng = jax.random.split(rng)

                # Create new confederate agent policy and critic
                policy, init_params = init_conditional_critic(
                    config, env, init_conf_rng, obs_dim_override=aug_obs_dim
                )

                # Create a train_state and optimizer for the newly initialzied model
                if config["ANNEAL_LR"]:
                    tx = optax.chain(
                        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                        optax.adam(learning_rate=linear_schedule, eps=1e-5),
                    )
                else:
                    tx = optax.chain(
                        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), 
                        optax.adam(config["LR"], eps=1e-5))
                    
                train_state = TrainState.create(
                    apply_fn=policy.network.apply,
                    params=init_params,
                    tx=tx,
                )

                # Reset envs for SP, XP, and MP
                rng, reset_rng_eval, reset_rng_sp, reset_rng_xp, reset_rng_mp, reset_rng_mp2 = jax.random.split(rng, 6)

                reset_rngs_sps = jax.random.split(reset_rng_sp, config["NUM_ENVS"])
                reset_rngs_xps = jax.random.split(reset_rng_xp, config["NUM_ENVS"])
                reset_rngs_mps = jax.random.split(reset_rng_mp, config["NUM_ENVS"])
                reset_rngs_mps2 = jax.random.split(reset_rng_mp2, config["NUM_ENVS"])

                obsv_xp, env_state_xp = jax.vmap(env.reset, in_axes=(0,))(reset_rngs_sps)
                obsv_sp, env_state_sp = jax.vmap(env.reset, in_axes=(0,))(reset_rngs_xps)
                obsv_mp, env_state_mp = jax.vmap(env.reset, in_axes=(0,))(reset_rngs_mps)
                obsv_mp2, env_state_mp2 = jax.vmap(env.reset, in_axes=(0,))(reset_rngs_mps2)

                # build a pytree that can hold the parameters for all checkpoints.
                ckpt_and_eval_interval = config["NUM_UPDATES"] // max(1, config["NUM_CHECKPOINTS"] - 1)
                num_ckpts = config["NUM_CHECKPOINTS"]
                def init_ckpt_array(params_pytree):
                    return jax.tree.map(
                        lambda x: jnp.zeros((num_ckpts,) + x.shape, x.dtype),
                        params_pytree
                    )

                # define evaluation function
                rng, eval_rng = jax.random.split(rng, 2)
                def per_id_run_episode_fixed_rng(conf_param, ego_id):
                    ego_param = partner_population.gather_agent_params(pop_buffer,
                                        agent_indices=ego_id * jnp.ones((1,), dtype=np.int32))
                    ego_param = jax.tree_map(lambda y: jnp.squeeze(y, 0), ego_param)
                    all_outs = run_n_agent_episodes(
                        rng=eval_rng, env=env,
                        ego_policy=policy, ego_param=ego_param,
                        teammate_policy=policy, teammate_param=conf_param,
                        ego_indices=ego_indices, teammate_indices=conf_indices,
                        max_episode_steps=config["ROLLOUT_LENGTH"],
                        num_eps=config["NUM_ARGMAX_ROLLOUT_EPS"]
                    )
                    return all_outs

                def _update_step(update_with_ckpt_runner_state, unused):
                    update_runner_state, checkpoint_array, ckpt_idx = update_with_ckpt_runner_state
                    (
                        train_state, pop_buffer,
                        env_state_sp, obsv_sp,
                        env_state_xp, obsv_xp,
                        env_state_mp, obsv_mp,
                        env_state_mp2, obsv_mp2,
                        last_dones_xp,
                        last_dones_sp,
                        last_dones_mp,
                        last_dones_mp2,
                        hstate_xp_conf, hstate_xp_ego,
                        hstate_sp_conf, hstate_sp_br,
                        hstate_mp_conf, hstate_mp_ego, hstate_mp_br,
                        hstate_mp2_conf, hstate_mp2_br,
                        rng, update_steps,
                        num_prev_trained_conf
                    ) = update_runner_state

                    # Identify the expected returns from the newly trained policy
                    # when interacting with the previously generated confederate
                    # policies
                    valid_sampling_indices = jnp.arange(config["POP_SIZE"])
                    run_all_rollouts = jax.vmap(per_id_run_episode_fixed_rng, in_axes=(None, 0))(
                        train_state.params,valid_sampling_indices)

                    # Mask out the XP returns against invalid policies
                    # resulting from IDs that are yet set to a specific
                    # confederate params
                    all_mean_returns = run_all_rollouts["returned_episode_returns"][:, :, 0].mean(axis=-1)
                    masked_mean_returns = jnp.where(
                        valid_sampling_indices >= num_prev_trained_conf, -jnp.inf, all_mean_returns
                    )

                    # Pick the right confederate params to act as the XP agent
                    max_means_id = masked_mean_returns.argmax()
                    xp_param = jax.tree_map(
                        lambda x: jnp.squeeze(x, 0),
                        partner_population.gather_agent_params(pop_buffer,
                                                               agent_indices=max_means_id * jnp.ones((1,), dtype=np.int32))
                    )

                    rng, rng_xp, rng_sp, rng_mp, rng_mp2 = jax.random.split(rng, 5)

                    def _env_step_conf_ego(runner_state, unused):
                        """
                        Confederate agents (conf_indices) are trained; ego agents (ego_indices) act as XP partners.
                        Returns updated runner_state and a Transition for the confederate.
                        """
                        train_state, xp_param, xp_id, env_state, last_obs, last_dones, \
                            last_conf_h, last_ego_h, rng = runner_state
                        rng, act_rng, partner_rng, step_rng = jax.random.split(rng, 4)

                        # Augment observations with one-hot agent IDs
                        obs_conf, obs_ego = augment_all_obs(
                            last_obs, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], 
                            augment_obs=augment_obs)
                        dones_conf = augment_done(last_dones, conf_indices, config["NUM_ENVS"])
                        dones_ego = augment_done(last_dones, ego_indices, config["NUM_ENVS"])

                        avail_actions = jax.vmap(env.get_avail_actions)(env_state.env_state)
                        avail_actions_conf = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in conf_indices], axis=0)
                        avail_actions_ego = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in ego_indices], axis=0)

                        # Add one-hot ID of XP teammate (for conditional critic)
                        xp_one_hot_id = jnp.eye(config["POP_SIZE"])[xp_id]
                        xp_one_hot_id = jnp.expand_dims(jnp.expand_dims(xp_one_hot_id, 0), 0)

                        # Confederate action
                        aux_obs = jnp.repeat(xp_one_hot_id, config["NUM_UNCONTROLLED_ACTORS"], axis=1)
                        act_conf, val_conf, pi_conf, new_conf_h = policy.get_action_value_policy(
                            params=train_state.params,
                            obs=obs_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"], -1),
                            done=dones_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_conf),
                            hstate=last_conf_h,
                            rng=act_rng,
                            aux_obs=aux_obs
                        )
                        logp_conf = pi_conf.log_prob(act_conf)
                        act_conf = act_conf.squeeze()
                        logp_conf = logp_conf.squeeze()
                        val_conf = val_conf.squeeze()

                        # Ego (XP partner) action
                        aux_obs_ego = jnp.repeat(xp_one_hot_id, config["NUM_CONTROLLED_ACTORS"], axis=1)
                        act_ego, _, _, new_ego_h = policy.get_action_value_policy(
                            params=xp_param,
                            obs=obs_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"], -1),
                            done=dones_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_ego),
                            hstate=last_ego_h,
                            rng=partner_rng,
                            aux_obs=aux_obs_ego
                        )
                        act_ego = act_ego.squeeze()

                        # Reconstruct action dict and step env
                        env_act = split_actions(act_ego, act_conf, ego_indices, conf_indices, config["NUM_ENVS"])
                        step_rngs = jax.random.split(step_rng, config["NUM_ENVS"])
                        obs_next, env_state_next, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                            step_rngs, env_state, env_act
                        )

                        # Conf reward: per conf agent, shape (n_conf*NUM_ENVS,)
                        conf_reward = jnp.concatenate(
                            [reward[f'agent_{i}'] for i in conf_indices], axis=0)

                        # Info concatenated over all conf agent slots, shape (n_conf*NUM_ENVS,) per key
                        info_conf = jax.tree.map(
                            lambda x: jnp.concatenate([x[:, i] for i in conf_indices], axis=0),
                            info
                        )
                        dones_conf_next = augment_done(done, conf_indices, config["NUM_ENVS"])

                        # Store confederate data in transition
                        transition = Transition(
                            done=dones_conf_next,
                            action=act_conf,
                            value=val_conf,
                            reward=conf_reward,
                            log_prob=logp_conf,
                            obs=obs_conf,
                            info=info_conf,
                            avail_actions=avail_actions_conf
                        )
                        new_runner_state = (train_state, xp_param, xp_id, env_state_next, obs_next, done,
                                            new_conf_h, new_ego_h, rng)
                        return new_runner_state, transition
                    
                    def _env_step_conf_br(runner_state, unused):
                        """
                        Confederate (conf_indices) and best response (ego_indices) both use the shared policy.
                        Returns updated runner_state, and Transitions for the confederate and best response.
                        """
                        train_state, env_state, last_obs, last_dones, \
                            last_conf_h, last_br_h, rng, current_trained_pop_id, reset_traj_batch = runner_state
                        rng, conf_rng, br_rng, step_rng = jax.random.split(rng, 4)

                        def gather_sampled(data_pytree, flat_indices, first_nonbatch_dim: int):
                            '''Sample from (ROLLOUT_LENGTH, NUM_ENVS, ...) using flat indices in [0, RL*NE).'''
                            batch_size = config["ROLLOUT_LENGTH"] * config["NUM_ENVS"]
                            flat_data = jax.tree.map(lambda x: x.reshape(batch_size, *x.shape[first_nonbatch_dim:]), data_pytree)
                            return jax.tree.map(lambda x: x[flat_indices], flat_data)

                        def gather_role_obs(obs_array, flat_indices, n_role):
                            '''Sample from (ROLLOUT_LENGTH, n_role * NUM_ENVS, aug_obs_dim)
                            using flat_indices in [0, ROLLOUT_LENGTH * NUM_ENVS).

                            Returns shape (n_role * NUM_ENVS, aug_obs_dim).
                            '''
                            rl = config["ROLLOUT_LENGTH"]
                            ne = config["NUM_ENVS"]
                            aug = obs_array.shape[-1]
                            # (rl, n_role * ne, aug) -> (rl, n_role, ne, aug) -> (rl, ne, n_role, aug)
                            reshaped = obs_array.reshape(rl, n_role, ne, aug).transpose(0, 2, 1, 3)
                            # flatten (rl, ne) -> (rl*ne, n_role, aug), then gather
                            flat = reshaped.reshape(rl * ne, n_role, aug)
                            sampled = flat[flat_indices]      # (ne, n_role, aug)
                            return sampled.transpose(1, 0, 2).reshape(n_role * ne, aug)

                        def gather_role_done(done_array, flat_indices, n_role):
                            '''Same as gather_role_obs but for 1-D done flags.
                            done_array: (ROLLOUT_LENGTH, n_role * NUM_ENVS)
                            Returns: (n_role * NUM_ENVS,)
                            '''
                            rl = config["ROLLOUT_LENGTH"]
                            ne = config["NUM_ENVS"]
                            reshaped = done_array.reshape(rl, n_role, ne).transpose(0, 2, 1)  # (rl, ne, n_role)
                            flat = reshaped.reshape(rl * ne, n_role)
                            sampled = flat[flat_indices]      # (ne, n_role)
                            return sampled.transpose(1, 0).reshape(n_role * ne)

                        def gather_role_hstate(hstate_pytree, flat_indices, n_role):
                            '''Sample from (ROLLOUT_LENGTH, n_layers, n_role * NUM_ENVS, ssm_size)
                            which is the S5 recurrent state topology.
                            '''
                            rl = config["ROLLOUT_LENGTH"]
                            ne = config["NUM_ENVS"]
                            def _gather_h(h):
                                n_layers = h.shape[1]
                                ssm_size = h.shape[3]
                                # (rl, n_layers, n_role*ne, ssm) -> (rl, n_layers, n_role, ne, ssm) -> (rl, ne, n_layers, n_role, ssm)
                                reshaped = h.reshape(rl, n_layers, n_role, ne, ssm_size).transpose(0, 3, 1, 2, 4)
                                flat = reshaped.reshape(rl * ne, n_layers, n_role, ssm_size)
                                sampled = flat[flat_indices] # (ne, n_layers, n_role, ssm_size)
                                # -> (n_layers, n_role, ne, ssm_size) to match original memory grouping semantics
                                sampled = sampled.transpose(1, 2, 0, 3)
                                return sampled.reshape(n_layers, n_role * ne, ssm_size)
                            return jax.tree.map(_gather_h, hstate_pytree)

                        if reset_traj_batch is not None:
                            rng, sample_rng = jax.random.split(rng)
                            needs_resample = last_dones["__all__"]

                            total_reset_states = config["ROLLOUT_LENGTH"] * config["NUM_ENVS"]
                            sampled_indices = jax.random.randint(sample_rng, shape=(config["NUM_ENVS"],), minval=0,
                                                                maxval=total_reset_states)

                            sampled_env_state = gather_sampled(reset_traj_batch.env_state, sampled_indices, first_nonbatch_dim=2)
                            sampled_conf_obs  = gather_role_obs(reset_traj_batch.conf_obs, sampled_indices, n_conf)
                            sampled_br_obs    = gather_role_obs(reset_traj_batch.partner_obs, sampled_indices, n_ego)
                            sampled_conf_done = gather_role_done(reset_traj_batch.conf_done, sampled_indices, n_conf)
                            sampled_br_done   = gather_role_done(reset_traj_batch.partner_done, sampled_indices, n_ego)

                            env_state = jax.tree.map(
                                lambda sampled, original: jnp.where(
                                    needs_resample.reshape((-1,) + (1,) * (original.ndim - 1)),
                                    sampled, original
                                ),
                                sampled_env_state,
                                env_state
                            )
                            needs_resample_conf = jnp.tile(needs_resample, n_conf)  # (n_conf*NUM_ENVS,)
                            needs_resample_ego  = jnp.tile(needs_resample, n_ego)   # (n_ego*NUM_ENVS,)
                            cur_conf_obs, cur_ego_obs = augment_all_obs(last_obs, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                            obs_conf = jnp.where(needs_resample_conf[:, jnp.newaxis], sampled_conf_obs, cur_conf_obs)
                            obs_ego  = jnp.where(needs_resample_ego[:, jnp.newaxis],  sampled_br_obs,   cur_ego_obs)
                            dones_conf = jnp.where(needs_resample_conf, sampled_conf_done, augment_done(last_dones, conf_indices, config["NUM_ENVS"]))
                            dones_ego  = jnp.where(needs_resample_ego,  sampled_br_done,  augment_done(last_dones, ego_indices,  config["NUM_ENVS"]))

                            # Reset recurrent hidden states for done environments (S5 only; None for MLP).
                            # gather_role_hstate already returns leaves shaped (1, n_role*NE, ssm) — the
                            # leading singleton matches the S5 init-hstate topology — so we do NOT re-add a
                            # newaxis here (that would produce (1, 1, B, ssm) and break the SSM vmap).
                            if last_conf_h is not None:
                                sampled_conf_hstate = gather_role_hstate(reset_traj_batch.conf_hstate, sampled_indices, n_conf)
                                last_conf_h = jax.tree.map(
                                    lambda sampled, original: jnp.where(needs_resample_conf[jnp.newaxis, :, jnp.newaxis], sampled, original),
                                    sampled_conf_hstate, last_conf_h)
                            if last_br_h is not None:
                                sampled_br_hstate = gather_role_hstate(reset_traj_batch.partner_hstate, sampled_indices, n_ego)
                                last_br_h = jax.tree.map(
                                    lambda sampled, original: jnp.where(needs_resample_ego[jnp.newaxis, :, jnp.newaxis], sampled, original),
                                    sampled_br_hstate, last_br_h)
                        else:
                            obs_conf, obs_ego = augment_all_obs(last_obs, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                            dones_conf = augment_done(last_dones, conf_indices, config["NUM_ENVS"])
                            dones_ego = augment_done(last_dones, ego_indices, config["NUM_ENVS"])

                        avail_actions = jax.vmap(env.get_avail_actions)(env_state.env_state)
                        avail_actions_conf = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in conf_indices], axis=0)
                        avail_actions_ego = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in ego_indices], axis=0)

                        # One-hot ID for conditional critic
                        sp_one_hot_id = jnp.eye(config["POP_SIZE"])[current_trained_pop_id]
                        sp_one_hot_id = jnp.expand_dims(jnp.expand_dims(sp_one_hot_id, 0), 0)

                        # Confederate action
                        aux_obs_conf = jnp.repeat(sp_one_hot_id, config["NUM_UNCONTROLLED_ACTORS"], 1)
                        act_conf, val_conf, pi_conf, new_conf_h = policy.get_action_value_policy(
                            params=train_state.params,
                            obs=obs_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"], -1),
                            done=dones_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_conf),
                            hstate=last_conf_h,
                            rng=conf_rng,
                            aux_obs=aux_obs_conf
                        )
                        logp_conf = pi_conf.log_prob(act_conf)
                        act_conf = act_conf.squeeze()
                        logp_conf = logp_conf.squeeze()
                        val_conf = val_conf.squeeze()

                        # Best response (ego slot) action
                        aux_obs_ego = jnp.repeat(sp_one_hot_id, config["NUM_CONTROLLED_ACTORS"], 1)
                        act_br, val_br, pi_br, new_br_h = policy.get_action_value_policy(
                            params=train_state.params,
                            obs=obs_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"], -1),
                            done=dones_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_ego),
                            hstate=last_br_h,
                            rng=br_rng,
                            aux_obs=aux_obs_ego
                        )
                        logp_br = pi_br.log_prob(act_br)
                        act_br = act_br.squeeze()
                        logp_br = logp_br.squeeze()
                        val_br = val_br.squeeze()

                        # Reconstruct action dict and step env
                        env_act = split_actions(act_br, act_conf, ego_indices, conf_indices, config["NUM_ENVS"])
                        step_rngs = jax.random.split(step_rng, config["NUM_ENVS"])
                        obs_next, env_state_next, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                            step_rngs, env_state, env_act
                        )
                        info_conf = jax.tree.map(
                            lambda x: jnp.concatenate([x[:, i] for i in conf_indices], axis=0),
                            info
                        )
                        info_br = jax.tree.map(
                            lambda x: jnp.concatenate([x[:, i] for i in ego_indices], axis=0),
                            info
                        )

                        dones_conf_next = augment_done(done, conf_indices, config["NUM_ENVS"])
                        dones_ego_next = augment_done(done, ego_indices, config["NUM_ENVS"])
                        # Direct per-agent rewards, shape (n_conf*NUM_ENVS,) and (n_ego*NUM_ENVS,)
                        reward_conf = jnp.concatenate(
                            [reward[f'agent_{i}'] for i in conf_indices], axis=0)
                        reward_br = jnp.concatenate(
                            [reward[f'agent_{i}'] for i in ego_indices], axis=0)

                        # Store confederate data in transition
                        transition_conf = Transition(
                            done=dones_conf_next,
                            action=act_conf,
                            value=val_conf,
                            reward=reward_conf,
                            log_prob=logp_conf,
                            obs=obs_conf,
                            info=info_conf,
                            avail_actions=avail_actions_conf
                        )
                        # Store best response data in transition
                        transition_br = Transition(
                            done=dones_ego_next,
                            action=act_br,
                            value=val_br,
                            reward=reward_br,
                            log_prob=logp_br,
                            obs=obs_ego,
                            info=info_br,
                            avail_actions=avail_actions_ego
                        )
                        new_runner_state = (train_state, env_state_next, obs_next, done,
                                            new_conf_h, new_br_h, rng, current_trained_pop_id, reset_traj_batch)
                        return new_runner_state, (transition_conf, transition_br)

                    def _env_step_mixed(runner_state, unused):
                        """
                        Confederate acts; ego slot is randomly ego_param or BR (train_state).
                        Returns a ResetTransition for resetting to env states encountered here.
                        """
                        train_state_conf, ego_param, env_state, last_obs, last_dones, \
                            last_conf_h, last_ego_h, last_br_h, rng, current_trained_pop_id = runner_state
                        rng, act_rng, ego_act_rng, br_act_rng, partner_choice_rng, step_rng = jax.random.split(rng, 6)

                        obs_conf, obs_ego = augment_all_obs(last_obs, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                        dones_conf = augment_done(last_dones, conf_indices, config["NUM_ENVS"])
                        dones_ego = augment_done(last_dones, ego_indices, config["NUM_ENVS"])

                        avail_actions = jax.vmap(env.get_avail_actions)(env_state.env_state)
                        avail_actions_conf = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in conf_indices], axis=0)
                        avail_actions_ego = jnp.concatenate(
                            [avail_actions[f'agent_{i}'].astype(jnp.float32) for i in ego_indices], axis=0)

                        xp_one_hot_id = jnp.eye(config["POP_SIZE"])[current_trained_pop_id]
                        xp_one_hot_id = jnp.expand_dims(jnp.expand_dims(xp_one_hot_id, 0), 0)

                        # Confederate action
                        aux_obs_conf = jnp.repeat(xp_one_hot_id, config["NUM_UNCONTROLLED_ACTORS"], axis=1)
                        act_conf, val_conf, pi_conf, new_conf_h = policy.get_action_value_policy(
                            params=train_state_conf.params,
                            obs=obs_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"], -1),
                            done=dones_conf.reshape(1, config["NUM_UNCONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_conf),
                            hstate=last_conf_h,
                            rng=act_rng,
                            aux_obs=aux_obs_conf
                        )
                        logp_conf = pi_conf.log_prob(act_conf)
                        act_conf = act_conf.squeeze()
                        logp_conf = logp_conf.squeeze()
                        val_conf = val_conf.squeeze()

                        # Ego slot: compute both ego_param and BR actions, then randomly mix
                        aux_obs_ego = jnp.repeat(xp_one_hot_id, config["NUM_CONTROLLED_ACTORS"], axis=1)
                        act_ego, _, _, new_ego_h = policy.get_action_value_policy(
                            params=ego_param,
                            obs=obs_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"], -1),
                            done=dones_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_ego),
                            hstate=last_ego_h,
                            rng=ego_act_rng,
                            aux_obs=aux_obs_ego
                        )
                        act_br_ego, _, _, new_br_h = policy.get_action_value_policy(
                            params=train_state.params,
                            obs=obs_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"], -1),
                            done=dones_ego.reshape(1, config["NUM_CONTROLLED_ACTORS"]),
                            avail_actions=jax.lax.stop_gradient(avail_actions_ego),
                            hstate=last_br_h,
                            rng=br_act_rng,
                            aux_obs=aux_obs_ego
                        )
                        act_ego = act_ego.squeeze()
                        act_br_ego = act_br_ego.squeeze()
                        # Randomly choose ego or BR for each env (one choice per env, tiled across ego slots)
                        partner_choice = jax.random.randint(partner_choice_rng, shape=(config["NUM_ENVS"],), minval=0, maxval=2)
                        partner_choice_tiled = jnp.tile(partner_choice, n_ego)  # (n_ego*NUM_ENVS,)
                        act_ego_mixed = jnp.where(partner_choice_tiled == 0, act_ego, act_br_ego)

                        # Reconstruct action dict and step env
                        env_act = split_actions(act_ego_mixed, act_conf, ego_indices, conf_indices, config["NUM_ENVS"])
                        step_rngs = jax.random.split(step_rng, config["NUM_ENVS"])
                        obs_next, env_state_next, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                            step_rngs, env_state, env_act
                        )

                        reset_transition = ResetTransition(
                            env_state=env_state,
                            conf_obs=obs_conf,   # already augmented
                            partner_obs=obs_ego, # already augmented
                            conf_done=dones_conf,
                            partner_done=dones_ego,
                            # PRE-step hidden states. We record the best-response hstate (not the mixed
                            # ego's) because SMP resets resume the best response, not the xp ego.
                            conf_hstate=last_conf_h,
                            partner_hstate=last_br_h
                        )
                        new_runner_state = (train_state_conf, ego_param, env_state_next, obs_next, done,
                                            new_conf_h, new_ego_h, new_br_h, rng, current_trained_pop_id)
                        return new_runner_state, reset_transition
 
                    # Snapshot the PRE-rollout hidden states. These are the correct truncated-BPTT
                    # init hstates for replaying the stored trajectories during the update epochs.
                    # (For MLP these are all None, so this is a no-op.)
                    rollout_start_hstate_xp_conf = hstate_xp_conf
                    rollout_start_hstate_sp_conf = hstate_sp_conf
                    rollout_start_hstate_sp_br = hstate_sp_br
                    rollout_start_hstate_mp2_conf = hstate_mp2_conf
                    rollout_start_hstate_mp2_br = hstate_mp2_br

                    # Do XP rollout (based on train_state params and the param in pop_buffer identified in Step 1)
                    runner_state_xp = (train_state, xp_param, max_means_id, env_state_xp, obsv_xp, last_dones_xp,
                                       hstate_xp_conf, hstate_xp_ego, rng_xp)
                    runner_state_xp, traj_batch_xp = jax.lax.scan(
                        _env_step_conf_ego, runner_state_xp, None, config["ROLLOUT_LENGTH"])
                    (train_state, xp_param, max_means_id, env_state_xp, last_obs_xp, last_dones_xp,
                     hstate_xp_conf, hstate_xp_ego, rng_xp) = runner_state_xp

                    # Do self-play (based on train_state params) rollout like in the IPPO code
                    runner_state_sp = (train_state, env_state_sp, obsv_sp, last_dones_sp,
                                       hstate_sp_conf, hstate_sp_br, rng_sp, num_prev_trained_conf, None)
                    runner_state_sp, (traj_batch_sp_conf, traj_batch_sp_br) = jax.lax.scan(
                        _env_step_conf_br, runner_state_sp, None, config["ROLLOUT_LENGTH"])
                    (train_state, env_state_sp, last_obs_sp, last_dones_sp,
                     hstate_sp_conf, hstate_sp_br, rng_sp, num_prev_trained_conf, mp_traj_batch) = runner_state_sp

                    # Step 4
                    # Do MP rollout (based on train_state params and the param in pop_buffer identified in Step 1)
                    runner_state_mp = (train_state, xp_param, env_state_mp, obsv_mp, last_dones_mp,
                                       hstate_mp_conf, hstate_mp_ego, hstate_mp_br, rng_mp, num_prev_trained_conf)
                    runner_state_mp, traj_batch_mp = jax.lax.scan(
                        _env_step_mixed, runner_state_mp, None, config["ROLLOUT_LENGTH"])
                    (train_state, xp_param, env_state_mp, last_obs_mp, last_dones_mp,
                     hstate_mp_conf, hstate_mp_ego, hstate_mp_br, rng_mp, num_prev_trained_conf) = runner_state_mp

                    runner_state_smp = (train_state, env_state_mp2, obsv_mp2, last_dones_mp2,
                                        hstate_mp2_conf, hstate_mp2_br, rng_mp2, num_prev_trained_conf, traj_batch_mp)
                    runner_state_smp, (traj_batch_smp0, traj_batch_smp1) = jax.lax.scan(
                        _env_step_conf_br, runner_state_smp, None, config["ROLLOUT_LENGTH"])
                    (train_state, env_state_mp2, last_obs_mp2, last_dones_mp2,
                     hstate_mp2_conf, hstate_mp2_br, rng_mp2, num_prev_trained_conf, mp2_traj_batch) = runner_state_smp
                    
                    def _calculate_gae(traj_batch, last_val):
                        def _get_advantages(gae_and_next_value, transition):
                            gae, next_value = gae_and_next_value
                            done, value, reward = (
                                transition.done,
                                transition.value,
                                transition.reward,
                            )
                            delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                            gae = (
                                delta
                                + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                            )
                            return (gae, value), gae

                        _, advantages = jax.lax.scan(
                            _get_advantages,
                            (jnp.zeros_like(last_val), last_val),
                            traj_batch,
                            reverse=True,
                            unroll=16,
                        )
                        return advantages, advantages + traj_batch.value

                    def _compute_advantages_and_targets(env_state, policy, policy_params, policy_hstate,
                                                    role_aug_obs, role_aug_dones, role_indices_ref,
                                                    traj_batch, value_idx=None):
                        '''Compute GAE advantages and value targets for one role group.

                        Args:
                            role_aug_obs:      augmented obs for the role group, shape (n_role*NUM_ENVS, aug_obs_dim)
                            role_aug_dones:    done flags, shape (n_role*NUM_ENVS,)
                            role_indices_ref:  static list of agent indices for this role (for avail_actions)
                        '''
                        avail_actions_all = jax.vmap(env.get_avail_actions)(env_state.env_state)
                        avail_actions = jnp.concatenate(
                            [avail_actions_all[f'agent_{i}'].astype(jnp.float32) for i in role_indices_ref], axis=0)

                        # Add one-hot ID of interaction teammate (for conditional critic)
                        xp_one_hot_id = jnp.eye(config["POP_SIZE"])[value_idx]
                        xp_one_hot_id = jnp.expand_dims(jnp.expand_dims(xp_one_hot_id, 0), 0)

                        n_actors = role_aug_obs.shape[0]
                        aux_obs = jnp.repeat(xp_one_hot_id, n_actors, axis=1)

                        _, vals, _, _ = policy.get_action_value_policy(
                            params=policy_params,
                            obs=role_aug_obs.reshape(1, n_actors, -1),
                            done=role_aug_dones.reshape(1, n_actors),
                            avail_actions=jax.lax.stop_gradient(avail_actions),
                            hstate=policy_hstate,
                            rng=jax.random.PRNGKey(0),  # dummy key as we don't sample actions
                            aux_obs=aux_obs
                        )
                        last_val = vals.squeeze()
                        advantages, targets = _calculate_gae(traj_batch, last_val)
                        return advantages, targets

                    # Pre-augment last observations for each role group
                    last_obs_xp_conf, last_obs_xp_ego = augment_all_obs(last_obs_xp, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                    last_dones_xp_conf = augment_done(last_dones_xp, conf_indices, config["NUM_ENVS"])
                    last_obs_sp_conf, last_obs_sp_ego = augment_all_obs(last_obs_sp, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                    last_dones_sp_conf = augment_done(last_dones_sp, conf_indices, config["NUM_ENVS"])
                    last_dones_sp_ego = augment_done(last_dones_sp, ego_indices, config["NUM_ENVS"])
                    last_obs_mp2_conf, last_obs_mp2_ego = augment_all_obs(last_obs_mp2, conf_indices, ego_indices, num_agents, config["NUM_ENVS"], augment_obs=augment_obs)
                    last_dones_mp2_conf = augment_done(last_dones_mp2, conf_indices, config["NUM_ENVS"])
                    last_dones_mp2_ego = augment_done(last_dones_mp2, ego_indices, config["NUM_ENVS"])

                    # 5a) Compute conf advantages for XP (conf-ego) interaction
                    advantages_xp_conf, targets_xp_conf = _compute_advantages_and_targets(
                        env_state_xp, policy, train_state.params, hstate_xp_conf,
                        last_obs_xp_conf, last_dones_xp_conf, conf_indices,
                        traj_batch_xp, value_idx=max_means_id)

                    # 5b) Compute conf and br advantages for SP (conf-br) interaction
                    advantages_sp_conf, targets_sp_conf = _compute_advantages_and_targets(
                        env_state_sp, policy, train_state.params, hstate_sp_conf,
                        last_obs_sp_conf, last_dones_sp_conf, conf_indices,
                        traj_batch_sp_conf, value_idx=num_prev_trained_conf)

                    advantages_sp_br, targets_sp_br = _compute_advantages_and_targets(
                        env_state_sp, policy, train_state.params, hstate_sp_br,
                        last_obs_sp_ego, last_dones_sp_ego, ego_indices,
                        traj_batch_sp_br, value_idx=num_prev_trained_conf)

                    # 5c) Compute advantages from MP interactions
                    advantages_mp_conf, targets_mp_conf = _compute_advantages_and_targets(
                        env_state_mp2, policy, train_state.params, hstate_mp2_conf,
                        last_obs_mp2_conf, last_dones_mp2_conf, conf_indices,
                        traj_batch_smp0, value_idx=num_prev_trained_conf)

                    advantages_mp_br, targets_mp_br = _compute_advantages_and_targets(
                        env_state_mp2, policy, train_state.params, hstate_mp2_br,
                        last_obs_mp2_ego, last_dones_mp2_ego, ego_indices,
                        traj_batch_smp1, value_idx=num_prev_trained_conf)
                    
                    def _update_epoch(update_state, unused):
                        def _compute_ppo_value_loss(pred_value, traj_batch, target_v):
                            '''Value loss function for PPO'''
                            value_pred_clipped = traj_batch.value + (
                                pred_value - traj_batch.value
                                ).clip(
                                -config["CLIP_EPS"], config["CLIP_EPS"])
                            value_losses = jnp.square(pred_value - target_v)
                            value_losses_clipped = jnp.square(value_pred_clipped - target_v)
                            value_loss = (
                                jnp.maximum(value_losses, value_losses_clipped).mean()
                            )
                            return value_loss
                    
                        def _compute_ppo_pg_loss(log_prob, traj_batch, gae):
                            '''Policy gradient loss function for PPO'''
                            ratio = jnp.exp(log_prob - traj_batch.log_prob)
                            gae_norm = (gae - gae.mean()) / (gae.std() + 1e-8)
                            pg_loss_1 = ratio * gae_norm
                            pg_loss_2 = jnp.clip(
                                ratio, 
                                1.0 - config["CLIP_EPS"], 
                                1.0 + config["CLIP_EPS"]) * gae_norm
                            pg_loss = -jnp.mean(jnp.minimum(pg_loss_1, pg_loss_2))
                            return pg_loss

                        def _update_minbatch_conf(train_state_conf, batch_infos):
                            minbatch_xp, minbatch_sp1, minbatch_sp2, minbatch_mp1,  minbatch_mp2, xp_id, sp_id = batch_infos
                            # Per-minibatch PRE-rollout init hstates (None for MLP). Each interaction
                            # type replays with its own recorded init hstate.
                            init_hs_xp, traj_batch_xp, advantages_xp, returns_xp = minbatch_xp
                            init_hs_sp1, traj_batch_sp1, advantages_sp1, returns_sp1 = minbatch_sp1
                            init_hs_sp2, traj_batch_sp2, advantages_sp2, returns_sp2 = minbatch_sp2
                            init_hs_mp1, traj_batch_mp1, advantages_mp1, returns_mp1 = minbatch_mp1
                            init_hs_mp2, traj_batch_mp2, advantages_mp2, returns_mp2 = minbatch_mp2

                            def _loss_fn_conf(params, traj_batch_xp, gae_xp, target_v_xp, 
                                            traj_batch_sp, gae_sp, target_v_sp, 
                                            traj_batch_sp2, gae_sp2, target_v_sp2, 
                                            traj_batch_mp, gae_mp, target_v_mp,
                                            traj_batch_mp2, gae_mp2, target_v_mp2):
                                # get policy and value of confederate versus ego and best response agents respectively
                                xp_one_hot_id = jnp.eye(config["POP_SIZE"])[xp_id]                    
                                xp_one_hot_id = jnp.expand_dims(
                                    jnp.expand_dims(
                                        xp_one_hot_id, 0
                                    ), 0
                                )

                                sp_one_hot_id = jnp.eye(config["POP_SIZE"])[sp_id]                    
                                sp_one_hot_id = jnp.expand_dims(
                                    jnp.expand_dims(
                                        sp_one_hot_id, 0
                                    ), 0
                                )
                                
                                # Agent_0 (confederate) action using policy interface
                                aux_obs_xp = jnp.repeat(xp_one_hot_id, traj_batch_xp.obs.shape[1], axis=1)
                                aux_obs_xp = jnp.repeat(aux_obs_xp, traj_batch_xp.obs.shape[0], axis=0)

                                _, value_xp, pi_xp, _ = policy.get_action_value_policy(
                                    params=params,
                                    obs=traj_batch_xp.obs,
                                    done=traj_batch_xp.done,
                                    avail_actions=traj_batch_xp.avail_actions,
                                    hstate=init_hs_xp,
                                    rng=jax.random.PRNGKey(0), # only used for action sampling, which is not used here
                                    aux_obs=aux_obs_xp
                                )

                                aux_obs_sp = jnp.repeat(xp_one_hot_id, traj_batch_sp.obs.shape[1], axis=1)
                                aux_obs_sp = jnp.repeat(aux_obs_sp, traj_batch_sp.obs.shape[0], axis=0)
                                _, value_sp, pi_sp, _ = policy.get_action_value_policy(
                                    params=params,
                                    obs=traj_batch_sp.obs,
                                    done=traj_batch_sp.done,
                                    avail_actions=traj_batch_sp.avail_actions,
                                    hstate=init_hs_sp1,
                                    rng=jax.random.PRNGKey(0), # only used for action sampling, which is not used here
                                    aux_obs=aux_obs_sp
                                )

                                _, value_sp2, pi_sp2, _ = policy.get_action_value_policy(
                                    params=params,
                                    obs=traj_batch_sp2.obs,
                                    done=traj_batch_sp2.done,
                                    avail_actions=traj_batch_sp2.avail_actions,
                                    hstate=init_hs_sp2,
                                    rng=jax.random.PRNGKey(0), # only used for action sampling, which is not used here
                                    aux_obs=aux_obs_sp
                                )

                                _, value_mp, pi_mp, _ = policy.get_action_value_policy(
                                    params=params,
                                    obs=traj_batch_mp.obs,
                                    done=traj_batch_mp.done,
                                    avail_actions=traj_batch_mp.avail_actions,
                                    hstate=init_hs_mp1,
                                    rng=jax.random.PRNGKey(0), # only used for action sampling, which is not used here
                                    aux_obs=aux_obs_sp
                                )

                                _, value_mp2, pi_mp2, _ = policy.get_action_value_policy(
                                    params=params,
                                    obs=traj_batch_mp2.obs,
                                    done=traj_batch_mp2.done,
                                    avail_actions=traj_batch_mp2.avail_actions,
                                    hstate=init_hs_mp2,
                                    rng=jax.random.PRNGKey(0), # only used for action sampling, which is not used here
                                    aux_obs=aux_obs_sp
                                )

                                log_prob_xp = pi_xp.log_prob(traj_batch_xp.action)
                                log_prob_sp = pi_sp.log_prob(traj_batch_sp.action)
                                log_prob_sp2 = pi_sp2.log_prob(traj_batch_sp2.action)
                                log_prob_mp = pi_mp.log_prob(traj_batch_mp.action)
                                log_prob_mp2 = pi_mp2.log_prob(traj_batch_mp2.action)

                                
                                value_loss_xp = _compute_ppo_value_loss(value_xp, traj_batch_xp, target_v_xp)
                                value_loss_sp = _compute_ppo_value_loss(value_sp, traj_batch_sp, target_v_sp)
                                value_loss_sp2 = _compute_ppo_value_loss(value_sp2, traj_batch_sp2, target_v_sp2)
                                value_loss_mp = _compute_ppo_value_loss(value_mp, traj_batch_mp, target_v_mp)
                                value_loss_mp2 = _compute_ppo_value_loss(value_mp2, traj_batch_mp2, target_v_mp2)

                                pg_loss_xp = _compute_ppo_pg_loss(log_prob_xp, traj_batch_xp, gae_xp)
                                pg_loss_sp = _compute_ppo_pg_loss(log_prob_sp, traj_batch_sp, gae_sp)
                                pg_loss_sp2 = _compute_ppo_pg_loss(log_prob_sp2, traj_batch_sp2, gae_sp2)
                                pg_loss_mp = _compute_ppo_pg_loss(log_prob_mp, traj_batch_mp, gae_mp)
                                pg_loss_mp2 = _compute_ppo_pg_loss(log_prob_mp2, traj_batch_mp2, gae_mp2)


                                # Entropy for interaction with ego agent
                                entropy_xp = jnp.mean(pi_xp.entropy())
                                entropy_sp = jnp.mean(pi_sp.entropy())
                                entropy_sp2 = jnp.mean(pi_sp2.entropy())
                                entropy_mp = jnp.mean(pi_mp.entropy())
                                entropy_mp2 = jnp.mean(pi_mp2.entropy())

                                xp_pg_weight = -config["COMEDI_ALPHA"] # negate to minimize the ego agent's PG objective
                                sp_pg_weight = 1.0 
                                mp2_pg_weight = config["COMEDI_BETA"]

                                xp_loss = xp_pg_weight * pg_loss_xp + config["VF_COEF"] * value_loss_xp - config["ENT_COEF"] * entropy_xp
                                sp_loss = sp_pg_weight * pg_loss_sp + config["VF_COEF"] * value_loss_sp - config["ENT_COEF"] * entropy_sp
                                sp2_loss = sp_pg_weight * pg_loss_sp2 + config["VF_COEF"] * value_loss_sp2 - config["ENT_COEF"] * entropy_sp2
                                mp_loss = mp2_pg_weight * pg_loss_mp + config["VF_COEF"] * value_loss_mp - config["ENT_COEF"] * entropy_mp
                                mp2_loss = mp2_pg_weight * pg_loss_mp2 + config["VF_COEF"] * value_loss_mp2 - config["ENT_COEF"] * entropy_mp2

                                total_loss = sp_loss + sp2_loss + xp_loss + mp2_loss + mp_loss
                                return total_loss, (value_loss_xp, value_loss_sp + value_loss_sp2, value_loss_mp + value_loss_mp2, 
                                                    pg_loss_xp, pg_loss_sp + pg_loss_sp2, pg_loss_mp + pg_loss_mp2, 
                                                    entropy_xp, entropy_sp + entropy_sp2, entropy_mp + entropy_mp2)

                            grad_fn = jax.value_and_grad(_loss_fn_conf, has_aux=True)
                            (loss_val, aux_vals), grads = grad_fn(
                                train_state_conf.params, 
                                traj_batch_xp, advantages_xp, returns_xp, 
                                traj_batch_sp1, advantages_sp1, returns_sp1,
                                traj_batch_sp2, advantages_sp2, returns_sp2,
                                traj_batch_mp1, advantages_mp1, returns_mp1, 
                                traj_batch_mp2, advantages_mp2, returns_mp2)
                            train_state_conf = train_state_conf.apply_gradients(grads=grads)
                            return train_state_conf, (loss_val, aux_vals)
                        
                        (
                            train_state_conf, traj_batch_xp, 
                            traj_batch_sp_conf, traj_batch_sp_br, 
                            traj_batch_mp_conf, traj_batch_mp_br, 
                            advantages_xp_conf, advantages_sp_conf, 
                            advantages_sp_br, advantages_mp_conf, 
                            advantages_mp_br, targets_xp_conf, 
                            targets_sp_conf, targets_sp_br, 
                            targets_mp_conf, targets_mp_br, 
                            rng, xp_id, sp_id
                        ) = update_state

                        rng, perm_rng_xp, perm_rng_sp_conf, perm_rng_sp_br, perm_rng_mp2_conf, perm_rng_mp2_br = jax.random.split(rng, 6)

                        # Create minibatches for each agent and interaction type
                        # PRE-rollout snapshot hstates (None for MLP). _create_minibatches permutes/splits
                        # the hstate batch on axis 1, which matches the S5 (1, actors, ssm) topology.
                        minibatches_xp = _create_minibatches(
                            traj_batch_xp, advantages_xp_conf, targets_xp_conf, rollout_start_hstate_xp_conf,
                            config["NUM_UNCONTROLLED_ACTORS"], config["NUM_MINIBATCHES"], perm_rng_xp
                        )
                        minibatches_sp_conf = _create_minibatches(
                            traj_batch_sp_conf, advantages_sp_conf, targets_sp_conf, rollout_start_hstate_sp_conf,
                            config["NUM_UNCONTROLLED_ACTORS"], config["NUM_MINIBATCHES"], perm_rng_sp_conf
                        )
                        minibatches_sp_br = _create_minibatches(
                            traj_batch_sp_br, advantages_sp_br, targets_sp_br, rollout_start_hstate_sp_br,
                            config["NUM_CONTROLLED_ACTORS"], config["NUM_MINIBATCHES"], perm_rng_sp_br
                        )
                        minibatches_mp_conf = _create_minibatches(
                            traj_batch_mp_conf, advantages_mp_conf, targets_mp_conf, rollout_start_hstate_mp2_conf,
                            config["NUM_UNCONTROLLED_ACTORS"], config["NUM_MINIBATCHES"], perm_rng_mp2_conf
                        )
                        minibatches_mp_br = _create_minibatches(
                            traj_batch_mp_br, advantages_mp_br, targets_mp_br, rollout_start_hstate_mp2_br,
                            config["NUM_CONTROLLED_ACTORS"], config["NUM_MINIBATCHES"], perm_rng_mp2_br
                        )

                        # Update confederate
                        repeated_xp_id = jnp.repeat(xp_id, minibatches_xp[1].obs.shape[0], axis=0) 
                        repeated_sp_id = jnp.repeat(sp_id, minibatches_sp_br[1].obs.shape[0], axis=0) 
                        train_state_conf, total_loss_conf = jax.lax.scan(
                            _update_minbatch_conf, train_state_conf, (
                                minibatches_xp, minibatches_sp_conf, minibatches_sp_br,
                                minibatches_mp_conf, minibatches_mp_br, repeated_xp_id, repeated_sp_id
                            )
                        )

                        update_state = (train_state_conf, 
                            traj_batch_xp, traj_batch_sp_conf, traj_batch_sp_br, traj_batch_mp_conf, traj_batch_mp_br, 
                            advantages_xp_conf, advantages_sp_conf, advantages_sp_br, advantages_mp_conf, advantages_mp_br,
                            targets_xp_conf, targets_sp_conf, targets_sp_br, targets_mp_conf, targets_mp_br, 
                            rng, xp_id, sp_id
                        )
                        return update_state, total_loss_conf

                    # 3) PPO update
                    rng, sub_rng = jax.random.split(rng, 2)
                    update_state = (
                        train_state,
                        traj_batch_xp, traj_batch_sp_conf, 
                        traj_batch_sp_br, 
                        traj_batch_smp0, traj_batch_smp1, 
                        advantages_xp_conf, 
                        advantages_sp_conf, advantages_sp_br, 
                        advantages_mp_conf, advantages_mp_br,
                        targets_xp_conf, targets_sp_conf, 
                        targets_sp_br, targets_mp_conf, 
                        targets_mp_br, sub_rng,
                        max_means_id, num_prev_trained_conf
                    )
                    update_state, conf_losses = jax.lax.scan(
                        _update_epoch, update_state, None, config["UPDATE_EPOCHS"])
                    train_state = update_state[0]

                    (
                        conf_value_loss_xp, conf_value_loss_sp, conf_value_loss_mp, 
                        conf_pg_loss_xp, conf_pg_loss_sp, conf_pg_loss_mp, 
                        conf_entropy_xp, conf_entropy_sp, conf_entropy_mp
                    ) = conf_losses[1]

                    new_update_runner_state = (
                        train_state, pop_buffer,
                        env_state_sp, last_obs_sp,
                        env_state_xp, last_obs_xp,
                        env_state_mp, last_obs_mp,
                        env_state_mp2, last_obs_mp2,
                        last_dones_xp, last_dones_sp,
                        last_dones_mp, last_dones_mp2,
                        hstate_xp_conf, hstate_xp_ego,
                        hstate_sp_conf, hstate_sp_br,
                        hstate_mp_conf, hstate_mp_ego, hstate_mp_br,
                        hstate_mp2_conf, hstate_mp2_br,
                        rng, update_steps+1, num_prev_trained_conf
                    )

                    # Metrics
                    def mask_and_mean(x, mask):
                        return jnp.where(mask, x, 0).sum() / jnp.maximum(1, mask.sum())
                    
                    mask = traj_batch_xp.info.get("returned_episode", jnp.ones_like(traj_batch_xp.reward))
                    metric = jax.tree.map(lambda x: mask_and_mean(x, mask), traj_batch_xp.info)
                    metric["update_steps"] = update_steps
                    metric["value_loss_conf_xp"] = conf_value_loss_xp.mean()
                    metric["value_loss_conf_sp"] = conf_value_loss_sp.mean()
                    metric["value_loss_conf_mp"] = conf_value_loss_mp.mean()

                    metric["pg_loss_conf_xp"] = conf_pg_loss_xp.mean()
                    metric["pg_loss_conf_sp"] = conf_pg_loss_sp.mean()
                    metric["pg_loss_conf_mp"] = conf_pg_loss_mp.mean()

                    metric["entropy_conf_xp"] = conf_entropy_xp.mean()
                    metric["entropy_conf_sp"] = conf_entropy_sp.mean()
                    metric["entropy_conf_mp"] = conf_entropy_mp.mean()

                    metric["average_rewards_ego"] = jnp.mean(traj_batch_xp.reward)
                    metric["average_rewards_br_sp"] = jnp.mean(traj_batch_sp_br.reward)
                    metric["average_rewards_br_mp2"] = jnp.mean(traj_batch_smp1.reward)

                    return (new_update_runner_state, checkpoint_array, ckpt_idx+1), metric

                # XP eval against all policies in the buffer
                xp_eval_returns = jax.vmap(per_id_run_episode_fixed_rng, in_axes=(None, 0))(
                        train_state.params,jnp.arange(config["POP_SIZE"]))

                # SP performance against itself
                sp_eval_returns = run_n_agent_episodes(
                    eval_rng, env,
                    ego_policy=policy, ego_param=train_state.params,
                    teammate_policy=policy, teammate_param=train_state.params,
                    ego_indices=ego_indices, teammate_indices=conf_indices,
                    max_episode_steps=config["ROLLOUT_LENGTH"],
                    num_eps=config["NUM_EVAL_EPISODES"]
                )


                update_steps = 0
                init_done_xp = {k: jnp.zeros((config["NUM_ENVS"]), dtype=bool) for k in env.agents + ["__all__"]}
                init_done_sp = {k: jnp.zeros((config["NUM_ENVS"]), dtype=bool) for k in env.agents + ["__all__"]}
                init_done_mp = {k: jnp.zeros((config["NUM_ENVS"]), dtype=bool) for k in env.agents + ["__all__"]}
                init_done_mp2 = {k: jnp.zeros((config["NUM_ENVS"]), dtype=bool) for k in env.agents + ["__all__"]}

                # Initialize per-role hidden states for all rollout types (None for MLP).
                # Conf slots use NUM_UNCONTROLLED_ACTORS (n_conf*NUM_ENVS); ego/BR slots use
                # NUM_CONTROLLED_ACTORS (n_ego*NUM_ENVS).
                init_hstate_xp_conf = policy.init_hstate(config["NUM_UNCONTROLLED_ACTORS"])
                init_hstate_xp_ego = policy.init_hstate(config["NUM_CONTROLLED_ACTORS"])
                init_hstate_sp_conf = policy.init_hstate(config["NUM_UNCONTROLLED_ACTORS"])
                init_hstate_sp_br = policy.init_hstate(config["NUM_CONTROLLED_ACTORS"])
                init_hstate_mp_conf = policy.init_hstate(config["NUM_UNCONTROLLED_ACTORS"])
                init_hstate_mp_ego = policy.init_hstate(config["NUM_CONTROLLED_ACTORS"])
                init_hstate_mp_br = policy.init_hstate(config["NUM_CONTROLLED_ACTORS"])
                init_hstate_mp2_conf = policy.init_hstate(config["NUM_UNCONTROLLED_ACTORS"])
                init_hstate_mp2_br = policy.init_hstate(config["NUM_CONTROLLED_ACTORS"])

                update_runner_state = (
                    train_state, pop_buffer,
                    env_state_sp, obsv_sp,
                    env_state_xp, obsv_xp,
                    env_state_mp, obsv_mp,
                    env_state_mp2, obsv_mp2,
                    init_done_xp, init_done_sp,
                    init_done_mp, init_done_mp2,
                    init_hstate_xp_conf, init_hstate_xp_ego,
                    init_hstate_sp_conf, init_hstate_sp_br,
                    init_hstate_mp_conf, init_hstate_mp_ego, init_hstate_mp_br,
                    init_hstate_mp2_conf, init_hstate_mp2_br,
                    rng, update_steps,
                    num_existing_agents
                )

                checkpoint_array = init_ckpt_array(train_state.params)
                ckpt_idx = 0
                update_with_ckpt_runner_state = (update_runner_state, checkpoint_array, ckpt_idx, xp_eval_returns, sp_eval_returns)
                
                def _update_step_with_ckpt(state_with_ckpt, unused):
                    
                    (update_runner_state, checkpoint_array, ckpt_idx, xp_eval_returns, sp_eval_returns) = state_with_ckpt
                    train_state = update_runner_state[0]

                    # Single PPO update
                    new_state_with_ckpt, metric = _update_step(
                        (update_runner_state, checkpoint_array, ckpt_idx),
                        None
                    )
                    new_update_runner_state = new_state_with_ckpt[0]
                    rng, update_steps = new_update_runner_state[-3], new_update_runner_state[-2]
                    
                    # Decide if we store a checkpoint
                    # update steps is 1-indexed because it was incremented at the end of the update step
                    to_store = jnp.logical_or(jnp.equal(jnp.mod(update_steps-1, ckpt_and_eval_interval), 0),
                                            jnp.equal(update_steps, config["NUM_UPDATES"]))
                                  
                    def store_and_eval_ckpt(args):
                        ckpt_arr_conf, rng, cidx, _, _ = args
                        new_ckpt_arr_conf = jax.tree.map(
                            lambda c_arr, p: c_arr.at[cidx].set(p),
                            ckpt_arr_conf, train_state.params
                        )

                        # Eval trained agent against all params in the pool
                        xp_eval_returns = jax.vmap(per_id_run_episode_fixed_rng, in_axes=(None, 0))(
                            train_state.params, jnp.arange(config["POP_SIZE"]))
                        # Eval trained agent against itself
                        sp_eval_returns = run_n_agent_episodes(
                            eval_rng, env,
                            ego_policy=policy, ego_param=train_state.params,
                            teammate_policy=policy, teammate_param=train_state.params,
                            ego_indices=ego_indices, teammate_indices=conf_indices,
                            max_episode_steps=config["ROLLOUT_LENGTH"],
                            num_eps=config["NUM_EVAL_EPISODES"]
                        )
                        
                        return (new_ckpt_arr_conf, rng, cidx + 1, xp_eval_returns, sp_eval_returns)
                    
                    def skip_ckpt(args):
                        return args
                    
                    rng, store_and_eval_rng = jax.random.split(rng, 2)
                    (checkpoint_array, store_and_eval_rng, ckpt_idx, xp_eval_returns, sp_eval_returns) = jax.lax.cond(
                        to_store, 
                        store_and_eval_ckpt, 
                        skip_ckpt, 
                        (checkpoint_array, store_and_eval_rng, ckpt_idx, xp_eval_returns, sp_eval_returns)
                    )
                    
                    # Live logging + progress bar are handled by a single stateful callback
                    # (see common.live_log_utils.make_live_log_callback) that aggregates over
                    # the seed vmap axis and uses a monotonic global train_step. CoMeDi keeps
                    # all live per-update stats under "Train/*" (returns_prefix) because the
                    # end-of-run "Losses/*" keys are per-population-member line_series plots
                    # that must stay at the end of the run.
                    if progress_callback is not None:
                        jax.experimental.io_callback(progress_callback, None, metric)

                    return (new_update_runner_state, checkpoint_array, 
                            ckpt_idx, xp_eval_returns, sp_eval_returns), (metric, xp_eval_returns, sp_eval_returns)

                new_update_with_ckpt_runner_state, (metric, xp_eval_returns, sp_eval_returns) = jax.lax.scan(
                    _update_step_with_ckpt,
                    update_with_ckpt_runner_state,
                    xs=None,  # No per-step input data
                    length=config["NUM_UPDATES"],
                )
                new_update_runner_state, new_checkpoint_array, _, _ ,_ = new_update_with_ckpt_runner_state
                final_train_state = new_update_runner_state[0]

                updated_pop_buffer = partner_population.add_agent(pop_buffer, final_train_state.params)
                conf_checkpoints = new_checkpoint_array
                return updated_pop_buffer, (conf_checkpoints, metric, xp_eval_returns, sp_eval_returns)
            
            rngs = jax.random.split(rng, config["PARTNER_POP_SIZE"])
            rng, add_conf_iter_rngs = rngs[0], rngs[1:]

            iter_ids = jnp.arange(1, config["PARTNER_POP_SIZE"])
            final_population_buffer, (conf_checkpoints, metric, xp_eval_returns, sp_eval_returns) = jax.lax.scan(
                add_conf_policy, population_buffer, (iter_ids, add_conf_iter_rngs)
            )

            out = {
                "final_params_conf": final_population_buffer.params,
                "checkpoints_conf": conf_checkpoints,
                "metrics": metric,
                "last_ep_infos_xp": xp_eval_returns,
                "last_ep_infos_sp": sp_eval_returns
            }
            
            return out
        return train
    
    train_fn = make_comedi_agents(config)
    out = train_fn(train_rng)
    return out

def get_comedi_population(config, out, env):
    '''
    Get the partner params and partner population for ego training.
    '''
    algorithm_config = config["algorithm"]
    comedi_pop_size = algorithm_config["PARTNER_POP_SIZE"]
    num_agents = env.num_agents
    raw_obs_dim = env.observation_space(env.agents[0]).shape[0]
    # Augmented obs includes a one-hot agent-ID vector only when EGO_INDICES is explicitly
    # provided (mirrors the conditional in train_comedi_partners). For lbf/lbf-fov-2 there is
    # no EGO_INDICES, so the trained obs_dim is the raw obs_dim.
    augment_obs = algorithm_config.get("EGO_INDICES") is not None
    aug_obs_dim = raw_obs_dim + num_agents if augment_obs else raw_obs_dim

    recurrent = algorithm_config.get("ACTOR_TYPE", "mlp") == "s5"

    # partner_params has shape (num_seeds, comedi_pop_size, ...)
    partner_params = out['final_params_conf']

    if recurrent:
        # S5 recurrent conditional-critic policy (mirrors initialize_s5_actor_with_conditional_critic)
        partner_policy = S5ActorWithConditionalCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
            pop_size=comedi_pop_size,  # used to create onehot agent id
            d_model=algorithm_config.get("S5_D_MODEL", 128),
            ssm_size=algorithm_config.get("S5_SSM_SIZE", 128),
            ssm_n_layers=algorithm_config.get("S5_N_LAYERS", 2),
            blocks=algorithm_config.get("S5_BLOCKS", 1),
            fc_hidden_dim=algorithm_config.get("S5_ACTOR_CRITIC_HIDDEN_DIM", 1024),
            fc_n_layers=algorithm_config.get("FC_N_LAYERS", 3),
            s5_activation=algorithm_config.get("S5_ACTIVATION", "full_glu"),
            s5_do_norm=algorithm_config.get("S5_DO_NORM", True),
            s5_prenorm=algorithm_config.get("S5_PRENORM", True),
            s5_do_gtrxl_norm=algorithm_config.get("S5_DO_GTRXL_NORM", True),
        )
    else:
        partner_policy = ActorWithConditionalCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
            pop_size=comedi_pop_size,  # used to create onehot agent id
            activation=algorithm_config.get("ACTIVATION", "tanh")
        )

    # Create partner population
    partner_population = AgentPopulation(
        pop_size=comedi_pop_size,
        policy_cls=partner_policy
    )

    return partner_params, partner_population

def run_comedi(config, wandb_logger):
    algorithm_config = dict(config["algorithm"])

    env = make_env(algorithm_config["ENV_NAME"], algorithm_config["ENV_KWARGS"])
    env = LogWrapper(env)

    log.info("Starting CoMeDi training...")
    start = time.time()

    num_seeds = algorithm_config["NUM_SEEDS"]
    pop_size = algorithm_config["PARTNER_POP_SIZE"]
    num_updates = _compute_num_updates(algorithm_config)
    # The scan over add_conf_policy trains pop_size-1 agents after the initial one
    total_updates = num_updates * (pop_size - 1)

    pbar = tqdm(total=total_updates, desc="CoMeDi Training", unit="update")
    # vmap fires num_seeds times per update step. This stateful callback advances the bar AND
    # live-logs per-update metrics (averaged over the seed axis) under "Train/*" with a monotonic
    # global train_step; see make_live_log_callback. All metrics fall through to the Train/ prefix
    # (no loss_key_map) because the end-of-run per-member "Losses/*" line_series must stay at end.
    progress_callback = make_live_log_callback(
        pbar, num_parallel=num_seeds, logger=wandb_logger, returns_prefix="Train/")

    # Generate multiple random seeds from the base seed
    rng = jax.random.PRNGKey(algorithm_config["TRAIN_SEED"])
    rngs = jax.random.split(rng, algorithm_config["NUM_SEEDS"])

    # Create a vmapped version of train_comedi_partners
    with jax.disable_jit(False):
        vmapped_train_fn = jax.jit(
            jax.vmap(
                partial(train_comedi_partners, env=env, config=algorithm_config,
                        logger=wandb_logger, progress_callback=progress_callback)
            )
        )
        out = vmapped_train_fn(rngs)

    pbar.close()

    end = time.time()
    log.info(f"CoMeDi training complete in {end - start} seconds")

    metric_names = get_metric_names(algorithm_config["ENV_NAME"])

    # Save FIRST so the checkpoint survives even if metric logging OOMs.
    savedir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    out_savepath = save_train_run(out, savedir, savename="saved_train_run")
    log_metrics(config, out, wandb_logger, metric_names, out_savepath)
    partner_params, partner_population = get_comedi_population(config, out, env)
    return partner_params, partner_population

def compute_sp_mask_and_ids(pop_size):
    cross_product = np.meshgrid(
        np.arange(pop_size),
        np.arange(pop_size)
    )
    agent_id_cartesian_product = np.stack([g.ravel() for g in cross_product], axis=-1)
    conf_ids = agent_id_cartesian_product[:, 0]
    ego_ids = agent_id_cartesian_product[:, 1]
    sp_mask = (conf_ids == ego_ids)
    return sp_mask, agent_id_cartesian_product

def log_metrics(config, outs, logger, metric_names: tuple, out_savepath):
    metrics = outs["metrics"]
    # trained_pop_size excludes the initial policy
    num_seeds, pop_size, num_updates = metrics["pg_loss_conf_sp"].shape
    # TODO: add the eval_ep_last_info metrics

    ### Log evaluation metrics
    # xp_eval_returns and sp_eval_returns logged at each evaluation only.
    algorithm_config = config["algorithm"]
    ckpt_and_eval_interval = max(1, num_updates // max(1, algorithm_config["NUM_CHECKPOINTS"] - 1))
    # Steps at which store_and_eval_ckpt fires (0-indexed, matching the update_step logged below)
    eval_steps = list(range(0, num_updates, ckpt_and_eval_interval))
    if (num_updates - 1) not in eval_steps:
        eval_steps.append(num_updates - 1)

    # shape (num_seeds, pop_size - 1, num_updates, num_eval_episodes, num_agents_per_game)
    all_returns_sp = np.asarray(outs["last_ep_infos_sp"]["returned_episode_returns"])
    # shape (num_seeds, pop_size - 1, num_updates, pop_size, num_eval_episodes, num_agents_per_game)
    all_returns_xp = np.asarray(outs["last_ep_infos_xp"]["returned_episode_returns"])

    # Average over seeds, then over agent pairs, episodes and num_agents_per_game
    sp_return_curve = all_returns_sp.mean(axis=(0, 3, 4))  # shape (pop_size - 1, num_updates)
    xp_return_curve = all_returns_xp.mean(axis=(0, 4, 5))  # shape (pop_size - 1, num_updates, pop_size)

    for num_add_policies in range(pop_size):
        for update_step in eval_steps:
            logger.log_item("Eval/AvgSPReturnCurve", sp_return_curve[num_add_policies, update_step], train_step=update_step)
            mean_xp_returns = xp_return_curve[num_add_policies, :, :(num_add_policies+1)].mean(axis=-1)
            logger.log_item("Eval/AvgXPReturnCurve", mean_xp_returns[update_step], train_step=update_step)
    logger.commit()

    ### Log population loss as multi-line plots, where each line is a different population member
    # both xp and xp metrics has shape (num_seeds, pop_size - 1, num_updates, update_epochs, num_minibatches)
    # Average over seeds
    processed_losses = {
        # Losses are already reduced to scalars per update (see the .mean() calls when
        # building `metric`), so metrics have shape (num_seeds, pop_size - 1, num_updates).
        # Averaging over seeds (axis 0) yields the desired (pop_size - 1, num_updates).
        "ConfPGLossSP": np.asarray(metrics["pg_loss_conf_sp"]).mean(axis=0),
        "ConfPGLossXP": np.asarray(metrics["pg_loss_conf_xp"]).mean(axis=0),
        "ConfPGLossMP": np.asarray(metrics["pg_loss_conf_mp"]).mean(axis=0),
        "ConfValLossSP": np.asarray(metrics["value_loss_conf_sp"]).mean(axis=0),
        "ConfValLossXP": np.asarray(metrics["value_loss_conf_xp"]).mean(axis=0),
        "ConfValLossMP": np.asarray(metrics["value_loss_conf_mp"]).mean(axis=0),
        "EntropySP": np.asarray(metrics["entropy_conf_sp"]).mean(axis=0),
        "EntropyXP": np.asarray(metrics["entropy_conf_xp"]).mean(axis=0),
        "EntropyMP": np.asarray(metrics["entropy_conf_mp"]).mean(axis=0),
    }

    xs = list(range(num_updates))
    keys = [f"pair {i}" for i in range(pop_size)]

    for loss_name, loss_data in processed_losses.items():
        logger.log_item(f"Losses/{loss_name}",
            wandb.plot.line_series(xs=xs, ys=loss_data, keys=keys,
            title=loss_name, xname="train_step")
        )

    ### Log artifacts (already saved by caller; just publish to wandb)
    if config["logger"]["log_train_out"]:
        logger.log_artifact(name="saved_train_run", path=out_savepath, type_name="train_run")

    # Cleanup locally logged out files
    if not config["local_logger"]["save_train_out"]:
        shutil.rmtree(out_savepath)
