"""
Wrapper that augments LBF observations with belief-model predictions.

Takes a partially-observable LBF env (e.g. fov=2) and concatenates each
agent's partial observation with the stage-1 categorical belief model's
decoded state estimate (one sampled value per component), run step-wise
with a per-agent LSTM carry:

- BeliefObsWrapper: appends the categorical belief model's decoded state
  estimate. Observation layout: [partial_obs (15), belief_sample (15)] = 30 dims.

Ported from the grounded-belief codebase (Johnny Liu).
"""

import os
from typing import Any
from functools import partial

import jax
import jax.numpy as jnp
from flax.struct import dataclass
from flax.serialization import from_bytes

from scripts.belief_model.belief_model import BeliefModel

# Belief-model architecture config (must match train_belief.py)
NUM_COMPONENTS = 15
ENCODER_HIDDEN = 512
DECODER_HIDDEN = 512

# Stage-1 categorical model config (must match train_belief.py)
STAGE1_VOCAB_SIZE = 26
STAGE1_VALUE_OFFSET = 8


@dataclass
class BeliefWrappedState:
    """Env state augmented with per-agent belief-model LSTM carries."""
    env_state: Any
    belief_carries: Any     # dict: per-agent LSTM carries
    rng: jnp.ndarray


class BeliefObsWrapper:
    """Appends the stage-1 belief model's decoded state estimate to obs.

    Each step, the belief model's LSTM encoder consumes the agent's partial
    obs and the decoder emits one sampled value per hidden-state component
    (15 values), which are concatenated onto the obs (15 -> 30 dims).

    With use_zeros=True, appends constant zeros of the same width instead
    (baseline that isolates the effect of the wider obs).
    """

    def __init__(self, env, belief_params=None, belief_model=None, use_zeros=False):
        self.env = env
        self.num_agents = env.num_agents
        self.agents = env.agents
        self.name = env.name
        self.use_zeros = use_zeros
        # Obs dim of the wrapped base env; lets eval code truncate the
        # augmented obs for policies trained on the base env.
        self.base_obs_dim = env.observation_space(env.agents[0]).shape[0]

        if not use_zeros:
            self.belief_params = belief_params

            if belief_model is None:
                belief_model = BeliefModel(
                    encoder_hidden=ENCODER_HIDDEN,
                    decoder_hidden=DECODER_HIDDEN,
                    component_configs=tuple(
                        ("categorical", STAGE1_VOCAB_SIZE, STAGE1_VALUE_OFFSET)
                        for _ in range(NUM_COMPONENTS)),
                )
            self.belief_model = belief_model

            self._step_encode = jax.jit(
                partial(belief_model.apply, belief_params, method=belief_model.step_encode))
            self._decode_belief = jax.jit(
                partial(belief_model.apply, belief_params, method=belief_model.decode_belief))

        from jaxmarl.environments import spaces as jaxmarl_spaces
        self.observation_spaces = {}
        for agent in self.agents:
            orig_space = env.observation_space(agent)
            new_shape = (orig_space.shape[0] + NUM_COMPONENTS,)
            self.observation_spaces[agent] = jaxmarl_spaces.Box(
                low=-jnp.inf * jnp.ones(new_shape, dtype=jnp.float32),
                high=jnp.inf * jnp.ones(new_shape, dtype=jnp.float32),
                shape=new_shape,
                dtype=jnp.float32,
            )
        self.action_spaces = env.action_spaces

    def _init_belief_carries(self):
        if self.use_zeros:
            return {agent: None for agent in self.agents}
        carry = self.belief_model.init_carry(batch_size=1)
        return {agent: carry for agent in self.agents}

    def _augment_obs(self, obs, belief_carries, rng):
        """Run belief encoder step + decode a state sample for each agent."""
        new_obs = {}
        new_carries = {}
        zeros = jnp.zeros(NUM_COMPONENTS, dtype=jnp.float32)
        for agent in self.agents:
            agent_obs = obs[agent]

            if self.use_zeros:
                belief_sample = zeros
                new_carries[agent] = belief_carries[agent]
            else:
                carry = belief_carries[agent]
                context, new_carry = self._step_encode(agent_obs[None, :], carry)
                rng, sample_rng = jax.random.split(rng)
                belief_sample = self._decode_belief(context, sample_rng)[0]  # (15,)
                new_carries[agent] = new_carry

            new_obs[agent] = jnp.concatenate([agent_obs.astype(jnp.float32),
                                              belief_sample.astype(jnp.float32)])
        return new_obs, new_carries, rng

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key, params=None):
        key, belief_rng = jax.random.split(key)
        obs, env_state = self.env.reset(key)
        belief_carries = self._init_belief_carries()

        obs, belief_carries, belief_rng = self._augment_obs(obs, belief_carries, belief_rng)

        state = BeliefWrappedState(
            env_state=env_state, belief_carries=belief_carries, rng=belief_rng)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state: BeliefWrappedState, actions, params=None):
        obs, env_state, reward, done, info = self.env.step(key, state.env_state, actions)

        if self.use_zeros:
            belief_carries = state.belief_carries
        else:
            # On episode reset, re-initialize carries
            reset_carries = self._init_belief_carries()
            belief_carries = jax.tree.map(
                lambda reset, prev: jax.lax.select(done["__all__"], reset, prev),
                reset_carries,
                state.belief_carries,
            )

        obs, belief_carries, belief_rng = self._augment_obs(obs, belief_carries, state.rng)

        new_state = BeliefWrappedState(
            env_state=env_state, belief_carries=belief_carries, rng=belief_rng)
        return obs, new_state, reward, done, info

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.env.action_space(agent)

    def get_avail_actions(self, state: BeliefWrappedState):
        return self.env.get_avail_actions(state.env_state)

    def render(self, state: BeliefWrappedState):
        self.env.render(state.env_state)


def load_stage1_belief_params(checkpoint_path=None):
    """Load stage-1 categorical belief model params from a checkpoint.

    No default checkpoint is bundled; checkpoint_path must be provided.
    """
    assert checkpoint_path is not None, \
        "load_stage1_belief_params requires an explicit checkpoint_path (no default checkpoint)"
    model = BeliefModel(
        encoder_hidden=ENCODER_HIDDEN,
        decoder_hidden=DECODER_HIDDEN,
        component_configs=tuple(
            ("categorical", STAGE1_VOCAB_SIZE, STAGE1_VALUE_OFFSET)
            for _ in range(NUM_COMPONENTS)),
    )
    dummy_obs = jnp.zeros((1, 1, 15), dtype=jnp.int32)
    dummy_tgt = jnp.zeros((1, 1, NUM_COMPONENTS), dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(0), dummy_obs, dummy_tgt)

    if not os.path.isabs(checkpoint_path):
        repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
        checkpoint_path = os.path.join(repo_root, checkpoint_path)

    with open(checkpoint_path, "rb") as f:
        params = from_bytes(params, f.read())
    return params
