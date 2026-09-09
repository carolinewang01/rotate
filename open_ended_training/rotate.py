'''Implementation of the ROTATE algorithm (Wang et al. 2025)
https://arxiv.org/abs/2505.23686

Command to run ROTATE only on LBF: 
python open_ended_training/run.py algorithm=rotate/lbf task=lbf label=test_rotate

Suggested debug command: 
python open_ended_training/run.py algorithm=rotate/lbf task=lbf label=test_rotate logger.mode=offline algorithm.NUM_OPEN_ENDED_ITERS=1 algorithm.TIMESTEPS_PER_ITER_PARTNER=1e5 algorithm.TIMESTEPS_PER_ITER_EGO=1e5
'''
import copy
from functools import partial
import logging
import time
from tqdm import tqdm

import jax
import jax.numpy as jnp

from agents.agent_interface import ActorWithDoubleCriticPolicy, MLPActorCriticPolicy, S5ActorCriticPolicy, S5ActorWithDoubleCriticPolicy
from agents.population_buffer import BufferedPopulation, add_partners_to_buffer, get_final_buffer
from agents.initialize_agents import initialize_s5_agent, initialize_mlp_agent, \
    initialize_actor_with_double_critic, initialize_s5_actor_with_double_critic
from common.n_agent_utils import get_ego_teammate_indices
from common.live_log_utils import make_live_log_callback
from common.plot_utils import get_metric_names
from envs import make_env
from envs.log_wrapper import LogWrapper
from open_ended_training.ppo_ego_with_buffer import (
    train_ppo_ego_agent_with_buffer,
    compute_ego_num_updates,
    EGO_LIVE_LOSS_KEYS, EGO_LIVE_RETURNS_PREFIX
)
from open_ended_training.rotate_without_pop import (
    train_regret_maximizing_partners,
    compute_partner_num_updates,
    log_metrics as log_metrics_without_pop,
    PARTNER_LIVE_LOSS_KEYS, PARTNER_LIVE_RETURNS_PREFIX
)
from open_ended_training.rotate_with_mixed_play import (
    train_regret_maximizing_partners as train_partners_with_mp, 
    log_metrics as log_mp_metrics
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def initialize_ego_agent(config, env, rng, obs_dim_override=None):
    """Initialize the ego agent, dispatching on config["ACTOR_TYPE"] (default s5)."""
    actor_type = config.get("ACTOR_TYPE", "s5")
    if actor_type == "s5":
        return initialize_s5_agent(config, env, rng, obs_dim_override=obs_dim_override)
    elif actor_type == "mlp":
        return initialize_mlp_agent(config, env, rng, obs_dim_override=obs_dim_override)
    else:
        raise ValueError(f"Unsupported ACTOR_TYPE for ROTATE ego: {actor_type!r}. "
                         "Choose from 's5', 'mlp'.")

def persistent_open_ended_training_step(carry, ego_policy, conf_policy, br_policy,
                                        partner_population, config, ego_config, env,
                                        logger=None, partner_progress_callback=None, ego_progress_callback=None):
    '''
    Train the ego agent against a growing population of regret-maximizing partners.
    Unlike the original implementation, the partner population persists across iterations.
    '''
    prev_ego_params, prev_conf_params, prev_br_params, population_buffer, rng, oel_iter_idx = carry
    rng, partner_rng, ego_rng, conf_init_rng, br_init_rng = jax.random.split(rng, 5)

    # Initialize or reuse confederate parameters based on config
    if config["REINIT_CONF"]:
        init_rngs = jax.random.split(conf_init_rng, config["PARTNER_POP_SIZE"])
        conf_params = jax.vmap(conf_policy.init_params)(init_rngs)
    else:
        conf_params = prev_conf_params

    # Initialize or reuse best response parameters based on config
    if config["REINIT_BR_TO_BR"]:
        init_rngs = jax.random.split(br_init_rng, config["PARTNER_POP_SIZE"])
        br_params = jax.vmap(br_policy.init_params)(init_rngs)
    elif config["REINIT_BR_TO_EGO"]:
        br_params = jax.tree.map(lambda x: x[jnp.newaxis, ...].repeat(config["PARTNER_POP_SIZE"], axis=0), prev_ego_params)
    else:
        br_params = prev_br_params
    
    # Train partner agents with ego_policy
    if config["PARTNER_ALGO"] == "rotate_without_pop":
        train_partners_fn = train_regret_maximizing_partners
    elif config["PARTNER_ALGO"] == "rotate_with_mixed_play":
        train_partners_fn = train_partners_with_mp
    else:
        raise ValueError(f"Invalid PARTNER_ALGO value: {config['PARTNER_ALGO']}")

    train_out = train_partners_fn(config, env,
                                  ego_params=prev_ego_params, ego_policy=ego_policy,
                                  conf_params=conf_params, conf_policy=conf_policy, 
                                  br_params=br_params, br_policy=br_policy, 
                                  partner_rng=partner_rng,
                                  logger=logger,
                                  progress_callback=partner_progress_callback)
        
    if config["EGO_TEAMMATE"] == "final":
        all_conf_params = train_out["final_params_conf"]
        
    elif config["EGO_TEAMMATE"] == "all":
        n_ckpts = config["PARTNER_POP_SIZE"] * config["NUM_CHECKPOINTS"]
        conf_ckpt_params= jax.tree.map(
            lambda x: x.reshape((n_ckpts,) + x.shape[2:]), 
            train_out["checkpoints_conf"]
        )
        all_conf_params = jax.tree.map(
            lambda x, y: jnp.concatenate([x, y], axis=0),
            conf_ckpt_params,
            train_out["final_params_conf"]
        )
    
    # Add all checkpoints and final parameters of all partners to the buffer
    updated_buffer = add_partners_to_buffer(partner_population, population_buffer, all_conf_params)

    # Train ego agent using the population buffer
    ego_out = train_ppo_ego_agent_with_buffer(
        config=ego_config,
        env=env,
        train_rng=ego_rng,
        ego_policy=ego_policy,
        init_ego_params=prev_ego_params,
        n_ego_train_seeds=1,
        partner_population=partner_population,
        population_buffer=updated_buffer,
        logger=logger,
        progress_callback=ego_progress_callback
    )

    updated_ego_parameters = ego_out["final_params"]
    updated_conf_parameters = train_out["final_params_conf"]
    updated_br_parameters = train_out["final_params_br"]

    # Remove initial dimension of 1, to ensure that input and output carry have the same dimension
    updated_ego_parameters = jax.tree_map(lambda x: x.squeeze(axis=0), updated_ego_parameters)

    carry = (updated_ego_parameters, updated_conf_parameters, updated_br_parameters, 
             updated_buffer, rng, oel_iter_idx + 1)
    return carry, (train_out, ego_out)


def train_persistent(rng, env, algorithm_config, ego_config,
                     logger=None, partner_progress_callback=None, ego_progress_callback=None):
    rng, init_ego_rng, init_conf_rng1, init_conf_rng2, init_br_rng, train_rng = jax.random.split(rng, 6)

    # Compute augmented obs_dim for parameter sharing (raw obs + one-hot agent ID)
    raw_obs_dim = env.observation_space(env.agents[0]).shape[0]
    ego_indices, teammate_indices = get_ego_teammate_indices(algorithm_config, env)
    augment_obs = algorithm_config.get("EGO_INDICES") is not None
    aug_obs_dim = raw_obs_dim + env.num_agents if augment_obs else raw_obs_dim

    # Architecture of the confederate/BR/population policies.
    partner_actor_type = algorithm_config.get("PARTNER_ACTOR_TYPE", "mlp")
    assert partner_actor_type in ("mlp", "s5"), \
        f"PARTNER_ACTOR_TYPE must be one of ('mlp', 's5'), got '{partner_actor_type}'"
    recurrent = partner_actor_type == "s5"

    if algorithm_config["PARTNER_ALGO"] == "rotate_with_mixed_play":
        missing = [k for k in ("COMEDI_ALPHA", "COMEDI_BETA") if k not in algorithm_config]
        assert not missing, (
            f"PARTNER_ALGO=rotate_with_mixed_play requires {missing}, which the rotate "
            f"configs do not set. Pass them explicitly, e.g. "
            f"+algorithm.COMEDI_ALPHA=1.0 +algorithm.COMEDI_BETA=0.5"
        )

    # Initialize ego agent
    ego_policy, init_ego_params = initialize_ego_agent(ego_config, env, init_ego_rng, obs_dim_override=aug_obs_dim)

    # Initialize confederate agent
    if recurrent:
        conf_policy = S5ActorWithDoubleCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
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
        conf_policy = ActorWithDoubleCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
            fc_hidden_dim=algorithm_config.get("FC_HIDDEN_DIM", 64),
        )
    init_conf_rngs = jax.random.split(init_conf_rng1, algorithm_config["PARTNER_POP_SIZE"])
    init_conf_params = jax.vmap(conf_policy.init_params)(init_conf_rngs)
    
    assert not (algorithm_config["REINIT_BR_TO_EGO"] and algorithm_config["REINIT_BR_TO_BR"]), "Cannot reinitialize br to both ego and br"
    if algorithm_config["REINIT_BR_TO_EGO"] or recurrent:
        br_policy = S5ActorCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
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
        br_policy = MLPActorCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=aug_obs_dim,
            fc_hidden_dim=algorithm_config.get("FC_HIDDEN_DIM", 64),
        )
    init_br_rngs = jax.random.split(init_br_rng, algorithm_config["PARTNER_POP_SIZE"])
    init_br_params = jax.vmap(br_policy.init_params)(init_br_rngs)
    
    # Create persistent partner population with BufferedPopulation
    # The max_pop_size must be large enough to hold all agents across all iterations

    if algorithm_config["EGO_TEAMMATE"] == "final":
        max_pop_size = algorithm_config["PARTNER_POP_SIZE"] * algorithm_config["NUM_OPEN_ENDED_ITERS"]
    elif algorithm_config["EGO_TEAMMATE"] == "all":
        max_pop_size = (algorithm_config["PARTNER_POP_SIZE"] * algorithm_config["NUM_CHECKPOINTS"] + 1) * \
                       algorithm_config["NUM_OPEN_ENDED_ITERS"]
    else:
        raise ValueError(f"Invalid EGO_TEAMMATE value: {algorithm_config['EGO_TEAMMATE']}")

    # hack to initialize the partner population's conf policy class with the right initializer shape.
    # Must match the confederate policy class or ego training fails on param-structure mismatch.
    if recurrent:
        conf_policy2, init_conf_params2 = initialize_s5_actor_with_double_critic(
            algorithm_config, env, init_conf_rng2, obs_dim_override=aug_obs_dim)
    else:
        conf_policy2, init_conf_params2 = initialize_actor_with_double_critic(
            algorithm_config, env, init_conf_rng2, obs_dim_override=aug_obs_dim)
    partner_population = BufferedPopulation(
        max_pop_size=max_pop_size,
        policy_cls=conf_policy2,
        sampling_strategy=algorithm_config["SAMPLING_STRATEGY"],
        staleness_coef=algorithm_config["STALENESS_COEF"],
        temp=algorithm_config["SCORE_TEMP"],
    )
    population_buffer = partner_population.reset_buffer(init_conf_params2)

    @jax.jit
    def open_ended_step_fn(carry, unused):
        return persistent_open_ended_training_step(carry, ego_policy, conf_policy, br_policy, 
                                                 partner_population, algorithm_config, ego_config, env,
                                                 logger=logger,
                                                 partner_progress_callback=partner_progress_callback,
                                                 ego_progress_callback=ego_progress_callback)
    
    init_carry = (init_ego_params, init_conf_params, init_br_params, population_buffer, train_rng, 0)
    final_carry, outs = jax.lax.scan(
        open_ended_step_fn, 
        init_carry, 
        xs=None,
        length=algorithm_config["NUM_OPEN_ENDED_ITERS"]
    )

    return outs

def run_rotate(config, wandb_logger):
    algorithm_config = dict(config["algorithm"])

    # Create only one environment instance
    env = make_env(algorithm_config["ENV_NAME"], algorithm_config["ENV_KWARGS"])
    env = LogWrapper(env)
    
    rng = jax.random.PRNGKey(algorithm_config["TRAIN_SEED"])
    rng, init_ego_rng = jax.random.split(rng)
    rngs = jax.random.split(rng, algorithm_config["NUM_SEEDS"])

    # initialize ego config
    ego_config = copy.deepcopy(algorithm_config)
    ego_config["TOTAL_TIMESTEPS"] = algorithm_config["TIMESTEPS_PER_ITER_EGO"]
    EGO_ARGS = algorithm_config.get("EGO_ARGS", {})
    ego_config.update(EGO_ARGS)

    log.info("Starting ROTATE training...")
    start_time = time.time()

    num_seeds = algorithm_config["NUM_SEEDS"]

    num_partner_updates = compute_partner_num_updates(algorithm_config)
    num_ego_updates = compute_ego_num_updates(ego_config)
    total_partner_updates = num_partner_updates * algorithm_config["NUM_OPEN_ENDED_ITERS"]
    total_ego_updates = num_ego_updates * algorithm_config["NUM_OPEN_ENDED_ITERS"]

    pbar_partner = tqdm(total=total_partner_updates, desc="ROTATE Partner Training", unit="update")
    pbar_ego = tqdm(total=total_ego_updates, desc="ROTATE Ego Training", unit="update")
    # vmap fires num_seeds * PARTNER_POP_SIZE times per partner update step; num_seeds per ego step.
    # These stateful callbacks advance the progress bar AND live-log per-update metrics (aggregated
    # over the seed/population axes) under the end-of-run naming scheme; see make_live_log_callback.
    partner_progress_callback = make_live_log_callback(
        pbar_partner, num_parallel=num_seeds * algorithm_config["PARTNER_POP_SIZE"],
        logger=wandb_logger, loss_key_map=PARTNER_LIVE_LOSS_KEYS,
        returns_prefix=PARTNER_LIVE_RETURNS_PREFIX)
    ego_progress_callback = make_live_log_callback(
        pbar_ego, num_parallel=num_seeds,
        logger=wandb_logger, loss_key_map=EGO_LIVE_LOSS_KEYS,
        returns_prefix=EGO_LIVE_RETURNS_PREFIX)

    DEBUG = False
    with jax.disable_jit(DEBUG):
        train_fn = jax.jit(jax.vmap(partial(train_persistent, 
                env=env, algorithm_config=algorithm_config, ego_config=ego_config,
                logger=wandb_logger,
                partner_progress_callback=partner_progress_callback,
                ego_progress_callback=ego_progress_callback
                )
            )
        )
        outs = train_fn(rngs)

    pbar_partner.close()
    pbar_ego.close()
    
    end_time = time.time()
    log.info(f"ROTATE training completed in {end_time - start_time} seconds.")

    metric_names = get_metric_names(algorithm_config["ENV_NAME"])
    
    ### Prepare return values for heldout evaluation
    teammate_outs, ego_outs = outs
    ego_params = jax.tree_map(lambda x: x[:, :, 0], ego_outs["final_params"]) # shape (num_seeds, num_open_ended_iters, 1, num_ckpts, leaf_dim)
    raw_obs_dim = env.observation_space(env.agents[0]).shape[0]
    augment_obs = algorithm_config.get("EGO_INDICES") is not None
    aug_obs_dim = raw_obs_dim + env.num_agents if augment_obs else raw_obs_dim
    # Use ego_config so the eval-time policy matches the trained ego architecture
    ego_policy, init_ego_params = initialize_ego_agent(ego_config, env, init_ego_rng, obs_dim_override=aug_obs_dim)

    ### Prep reduced version of outs for saving
    # Save only the buffer from the last iteration of OEL, rather than all iterations
    ego_outs["final_buffer"] = get_final_buffer(ego_outs["final_buffer"])
    # Do not save checkpoints_conf and checkpoints_br
    del teammate_outs["checkpoints_conf"]
    del teammate_outs["checkpoints_br"]

    ### Log metrics and save outs
    # live_logged=True: per-update loss/reward/return stats were already logged live during
    # training (via the make_live_log_callback callbacks above), so log_metrics skips them and
    # logs only the checkpoint-based Eval/* metrics that cannot be computed live.
    if algorithm_config["PARTNER_ALGO"] == "rotate_without_pop":
        log_metrics_without_pop(config, wandb_logger, (teammate_outs, ego_outs), metric_names,
                                live_logged=True)
    elif algorithm_config["PARTNER_ALGO"] == "rotate_with_mixed_play":
        log_mp_metrics(config, wandb_logger, (teammate_outs, ego_outs), metric_names)
    else:
        raise ValueError(f"Invalid PARTNER_ALGO value: {algorithm_config['PARTNER_ALGO']}")

    return ego_policy, ego_params, init_ego_params
