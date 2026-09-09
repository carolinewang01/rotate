import jax
import jax.numpy as jnp

from agents.agent_interface import ActorWithDoubleCriticPolicy, S5ActorCriticPolicy
from agents.population_buffer import BufferedPopulation, add_partners_to_buffer


def test_buffered_population():
    """Test basic functionality of BufferedPopulation class."""
    # Create a simple policy
    print("Creating policy")
    policy = ActorWithDoubleCriticPolicy(action_dim=5, obs_dim=10)

    # Create a population
    max_pop_size = 10
    print("Creating population")
    population = BufferedPopulation(max_pop_size=max_pop_size, policy_cls=policy)

    # Generate some random parameters as example
    rng = jax.random.PRNGKey(42)
    example_params = policy.init_params(rng)

    # Initialize buffer
    print("Initializing buffer")
    buffer = population.reset_buffer(example_params)

    # Check initial state
    assert buffer.filled.sum() == 0, f"Buffer should have 0 filled agents, got {buffer.filled.sum()}"
    assert buffer.filled_count[0] == 0, f"Buffer should have 0 filled agents, got {buffer.filled_count[0]}"

    # Add an agent
    print("Adding agent")
    rng, rng1 = jax.random.split(rng)
    agent1_params = policy.init_params(rng1)
    buffer = population.add_agent(buffer, agent1_params, score=1.5)

    # Check updated state
    assert buffer.filled.sum() == 1, f"Buffer should have 1 filled agent, got {buffer.filled.sum()}"
    assert buffer.filled_count[0] == 1, f"Buffer should have 1 filled agent, got {buffer.filled_count[0]}"

    # Add another agent
    print("Adding another agent")
    rng, rng2 = jax.random.split(rng)
    agent2_params = policy.init_params(rng2)
    buffer = population.add_agent(buffer, agent2_params, score=2.0)

    # Check updated state
    assert buffer.filled.sum() == 2, f"Buffer should have 2 filled agents, got {buffer.filled.sum()}"
    assert buffer.filled_count[0] == 2, f"Buffer should have 2 filled agents, got {buffer.filled_count[0]}"

    # Sample from buffer
    print("Sampling from buffer")
    rng, sample_rng = jax.random.split(rng)
    # Sample only n=1 to make age assertion reliable
    n_samples = 1
    indices, new_buffer = population.sample_agent_indices(buffer, n_samples, sample_rng)

    # Check that we got indices and buffer was updated
    assert indices.shape == (n_samples,), f"Indices shape should be ({n_samples},), got {indices.shape}"
    # Check that at least one age > 0. With n=1 sample, only one age is reset,
    # the other filled age (if present) should be incremented.
    assert jnp.any(new_buffer.ages > 0), f"At least one age should be > 0 after sampling n=1, got {new_buffer.ages}"

    print("BufferedPopulation tests passed!")
    return True


def _stack_distinct_params(policy, rng, n):
    """n independently initialized parameter sets, stacked on a leading axis.

    Distinct params per slot are what make an indexing bug observable: with
    identical params every slot returns the same action regardless of index.
    Freshly initialized networks are near-uniform, so sampled actions would still
    be driven almost entirely by the rng; scale each slot to pull the policies
    apart enough that a mis-gathered slot changes the action.
    """
    params = jax.vmap(policy.init_params)(jax.random.split(rng, n))
    scales = 1.0 + 10.0 * jnp.arange(n, dtype=jnp.float32)
    return jax.tree.map(
        lambda leaf: leaf * scales.reshape((n,) + (1,) * (leaf.ndim - 1)).astype(leaf.dtype),
        params)


def test_rotate():
    """Verify ROTATE's population adding behavior.

    ROTATE calls add_partners_to_buffer once per open-ended iteration with that
    iteration's confederate checkpoints plus their final params, and sizes the
    buffer so no eviction should ever occur (see rotate.py's max_pop_size).
    """
    partner_pop_size, num_checkpoints, num_oel_iters = 2, 3, 4
    # Mirrors rotate.py's EGO_TEAMMATE == "all" branch
    added_per_iter = partner_pop_size * num_checkpoints + 1
    max_pop_size = added_per_iter * num_oel_iters

    policy = ActorWithDoubleCriticPolicy(action_dim=5, obs_dim=10)
    population = BufferedPopulation(
        max_pop_size=max_pop_size, policy_cls=policy,
        sampling_strategy="plr", staleness_coef=0.3, temp=1.0,
    )

    rng = jax.random.PRNGKey(0)
    rng, example_rng = jax.random.split(rng)
    buffer = population.reset_buffer(policy.init_params(example_rng))

    added = []  # params in insertion order, to check slot placement
    for it in range(num_oel_iters):
        rng, iter_rng = jax.random.split(rng)
        iter_params = _stack_distinct_params(policy, iter_rng, added_per_iter)
        buffer = add_partners_to_buffer(population, buffer, iter_params)
        added.append(iter_params)

        expected = added_per_iter * (it + 1)
        assert buffer.filled_count[0] == expected, \
            f"After iter {it}, expected {expected} agents, got {buffer.filled_count[0]}"
        assert buffer.filled.sum() == expected, \
            f"After iter {it}, expected {expected} filled slots, got {buffer.filled.sum()}"

    # Buffer is exactly sized, so the final iteration must fill it without evicting
    assert buffer.filled.all(), "Buffer should be completely filled after the last iteration"
    assert buffer.filled_count[0] == max_pop_size, \
        f"Expected {max_pop_size} agents, got {buffer.filled_count[0]}"

    # Every partner should sit at its insertion index, and be retrievable there.
    # This is what get_actions relies on to hand each env the right agent's params.
    all_params = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *added)
    indices = jnp.arange(max_pop_size)
    gathered = population.gather_agent_params(buffer, indices)
    for got, want in zip(jax.tree.leaves(gathered), jax.tree.leaves(all_params)):
        assert jnp.array_equal(got, want), "Gathered params do not match insertion order"

    # The most recently added agents were never sampled, so their age is still 0
    assert buffer.ages[-1] == 0, f"Last-added agent should have age 0, got {buffer.ages[-1]}"

    print("ROTATE population adding tests passed!")
    return True


def _reference_get_actions(population, buffer, agent_indices, obs, done, avail_actions,
                           hstate, rng):
    """The pre-refactor BufferedPopulation.get_actions, kept verbatim as an oracle.

    BufferedPopulation.get_actions now delegates to AgentPopulation.get_actions.
    That switched the policy call from get_action_value_policy to get_action and
    routed the non-recurrent case through a different branch, so pin the outputs
    against the implementation it replaced.
    """
    # Index the buffer directly rather than via gather_agent_params, so that the oracle
    # shares no code with the implementation it is checking.
    gathered_params = jax.tree.map(lambda leaf: leaf[agent_indices], buffer.params)
    num_envs = agent_indices.squeeze().shape[0]
    rngs_batched = jax.random.split(rng, num_envs)

    def _get_action_one_env(params_i, obs_i, done_i, avail_i, hstate_i, rng_i):
        act_i, _, _, new_h_i = population.policy_cls.get_action_value_policy(
            params=params_i,
            obs=obs_i[jnp.newaxis, jnp.newaxis, :],
            done=done_i[jnp.newaxis, jnp.newaxis],
            avail_actions=avail_i[jnp.newaxis, jnp.newaxis, :],
            hstate=jax.tree.map(lambda h: h[..., jnp.newaxis, :], hstate_i),
            rng=rng_i,
        )
        return act_i.squeeze(), jax.tree.map(lambda h: h[..., 0, :], new_h_i)

    if hstate is not None:
        hstate_env_first = jax.tree.map(lambda h: jnp.moveaxis(h, -2, 0), hstate)
    else:
        hstate_env_first = None

    actions, new_hstate_env_first = jax.vmap(_get_action_one_env)(
        gathered_params, obs, done, avail_actions, hstate_env_first, rngs_batched
    )

    if new_hstate_env_first is not None:
        new_hstate = jax.tree.map(lambda h: jnp.moveaxis(h, 0, -2), new_hstate_env_first)
    else:
        new_hstate = None

    return actions, new_hstate


def _check_get_actions_matches_reference(policy, tag):
    num_envs, pop_size = 8, 4
    obs_dim, action_dim = policy.obs_dim, policy.action_dim

    population = BufferedPopulation(max_pop_size=pop_size, policy_cls=policy)
    rng = jax.random.PRNGKey(0)
    rng, example_rng, params_rng = jax.random.split(rng, 3)
    buffer = population.reset_buffer(policy.init_params(example_rng))

    pop_params = _stack_distinct_params(policy, params_rng, pop_size)
    for i in range(pop_size):
        buffer = population.add_agent(buffer, jax.tree.map(lambda x: x[i], pop_params))

    obs = jax.random.normal(jax.random.PRNGKey(7), (num_envs, obs_dim))
    done = jnp.zeros((num_envs,))
    avail_actions = jnp.ones((num_envs, action_dim))
    # Spread indices over the population so a mis-gather changes the result
    agent_indices = jnp.arange(num_envs) % pop_size
    hstate = population.init_hstate(num_envs)
    act_rng = jax.random.PRNGKey(1)

    args = (buffer, agent_indices, obs, done, avail_actions, hstate, act_rng)
    actions, new_hstate = population.get_actions(*args)
    ref_actions, ref_hstate = _reference_get_actions(population, *args)

    assert jnp.array_equal(actions, ref_actions), \
        f"{tag}: actions differ from reference: {actions} vs {ref_actions}"
    ref_leaves = jax.tree.leaves(ref_hstate)
    for got, want in zip(jax.tree.leaves(new_hstate), ref_leaves):
        assert got.shape == want.shape, f"{tag}: hstate shape {got.shape} != {want.shape}"
        assert jnp.allclose(got, want), f"{tag}: hstate values differ from reference"
    print(f"  {tag}: actions and hstate match the pre-refactor implementation")


def test_get_actions_matches_reference():
    """BufferedPopulation.get_actions must be unchanged by the delegation refactor."""
    print("Checking get_actions against the pre-refactor implementation")
    _check_get_actions_matches_reference(
        ActorWithDoubleCriticPolicy(action_dim=5, obs_dim=10), "MLP (hstate=None)")
    _check_get_actions_matches_reference(
        S5ActorCriticPolicy(action_dim=5, obs_dim=10, d_model=16, ssm_size=16,
                            ssm_n_layers=2, blocks=1, fc_hidden_dim=64),
        "S5 (recurrent)")
    print("get_actions reference tests passed!")
    return True


if __name__ == "__main__":
    # Run tests
    test_buffered_population()
    test_rotate()
    test_get_actions_matches_reference()
