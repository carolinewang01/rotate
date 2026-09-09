from functools import partial
import jax
import jax.numpy as jnp


class AgentPopulation:
    '''Base class for a population of homogeneous agents
    TODO: develop more complex population classes that can handle heterogeneous agents
    '''
    def __init__(self, pop_size, policy_cls):
        '''
        Args:
            pop_size: int, number of agents in the population
            policy_cls: an instance of the AgentPolicy class. The policy class for the population of agents
        '''
        self.pop_size = pop_size
        self.policy_cls = policy_cls # AgentPolicy class

    def sample_agent_indices(self, n, rng):
        '''Sample n indices from the population, with replacement.'''
        return jax.random.randint(rng, (n,), 0, self.pop_size)
    
    def gather_agent_params(self, pop_params, agent_indices):
        '''Gather the parameters of the agents specified by agent_indices.

        Args:
            pop_params: pytree of parameters for the population of agents of shape (pop_size, ...).
            agent_indices: indices with shape (num_envs,), each in [0, pop_size)
        '''
        def gather_leaf(leaf):
            # leaf shape: (num_envs,  ...)
            return jax.vmap(lambda idx: leaf[idx])(agent_indices)
        return jax.tree.map(gather_leaf, pop_params)
    
    def get_actions(self, pop_params, agent_indices, obs, done, avail_actions, hstate, rng, 
                    env_state=None, aux_obs=None, test_mode=False):
        '''
        Get the actions of the agents specified by agent_indices. 
        
        Args:
            pop_params: pytree of parameters for the population of agents of shape (pop_size, ...).
            agent_indices: indices with shape (num_envs,), each in [0, pop_size)
            obs: observations with shape (num_envs, ...) 
            done: done flags with shape (num_envs,)
            avail_actions: available actions with shape (num_envs, num_actions)
            hstate: hidden state with shape (num_envs, ...) or None if policy doesn't use hidden state
            rng: random key
            env_state: environment state with shape (num_envs, ...) or None if policy doesn't use env state
            aux_obs: an optional auxiliary vector to append to the observation
        Returns:
            actions: actions with shape (num_envs,)
            new_hstate: new hidden state with shape (num_envs, ...) or None
        '''
        gathered_params = self.gather_agent_params(pop_params, agent_indices)
        num_envs = agent_indices.squeeze().shape[0]
        rngs_batched = jax.random.split(rng, num_envs)

        if hstate is None:
            # Non-recurrent (MLP): the policy is memoryless and shape-agnostic, so a
            # plain vmap over the env axis suffices. Unchanged from the original impl.
            vmapped_get_action = jax.vmap(partial(self.policy_cls.get_action,
                                                  aux_obs=aux_obs,
                                                  env_state=env_state,
                                                  test_mode=test_mode))
            actions, new_hstate = vmapped_get_action(
                gathered_params, obs, done, avail_actions, hstate,
                rngs_batched)
            return actions, new_hstate

        # Recurrent (RNN/S5): these policies are sequence models, so a plain vmap over
        # the env axis does not work. Each forward pass needs explicit (seq_len, batch)
        # leading dims, and the hstate keeps its env axis at -2 rather than 0. So we
        # vmap one env at a time, handing each call a length-1 sequence.
        def _get_action_one_env(params_i, obs_i, done_i, avail_i, hstate_i, rng_i):
            # Reshape rather than index, since callers differ in the per-env shape they
            # pass: (obs_dim,) for a 2D caller, (1, obs_dim) for callers that pre-insert
            # a singleton dim (ppo_ego's rollout passes (num_envs, 1, obs_dim)).
            # hstate_i: leaves (..., H) — env axis stripped by outer vmap
            act_i, new_h_i = self.policy_cls.get_action(
                params_i,
                obs_i.reshape(1, 1, -1),                       # (1, 1, obs_dim)
                done_i.reshape(1, 1),                          # (1, 1)
                avail_i.reshape(1, 1, -1),                     # (1, 1, num_actions)
                jax.tree.map(lambda h: h[..., jnp.newaxis, :], hstate_i),
                rng_i,
                aux_obs=aux_obs,
                env_state=env_state,
                test_mode=test_mode,
            )
            # Squeeze (1,1) action -> scalar; drop the inserted singleton env axis
            return act_i.squeeze(), jax.tree.map(lambda h: h[..., 0, :], new_h_i)

        hstate_env_first = jax.tree.map(lambda h: jnp.moveaxis(h, -2, 0), hstate)
        actions, new_hstate_env_first = jax.vmap(_get_action_one_env)(
            gathered_params, obs, done, avail_actions, hstate_env_first, rngs_batched)
        new_hstate = jax.tree.map(lambda h: jnp.moveaxis(h, 0, -2), new_hstate_env_first)
        return actions, new_hstate
    
    def init_hstate(self, n: int, aux_info: dict=None):
        '''Initialize the hidden state for n members of the population.'''
        return self.policy_cls.init_hstate(n, aux_info)