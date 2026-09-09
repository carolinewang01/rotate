"""Smoke tests for the lbf-fov-2-grounded env (belief-augmented obs).

Run with: PYTHONPATH=. JAX_PLATFORMS=cpu python tests/test_belief_wrapper.py
"""
import jax
import jax.numpy as jnp

from envs import make_env
from envs.lbf.belief_wrapper import NUM_COMPONENTS


def test_zeros_baseline():
    env = make_env("lbf-fov-2-grounded", {"belief_checkpoint": "zeros"})
    base_dim = env.base_obs_dim
    assert base_dim == 15

    rng = jax.random.PRNGKey(0)
    obs, state = env.reset(rng)
    assert obs["agent_0"].shape == (base_dim + NUM_COMPONENTS,)
    # Belief part is all zeros for the baseline
    assert not jnp.any(obs["agent_0"][base_dim:])

    actions = {a: jnp.zeros((), dtype=int) for a in env.agents}
    obs, state, reward, done, info = env.step(rng, state, actions)
    assert obs["agent_1"].shape == (base_dim + NUM_COMPONENTS,)
    assert env.action_space("agent_0").n == 6
    print("test_zeros_baseline passed")


def test_jit_rollout():
    env = make_env("lbf-fov-2-grounded", {"belief_checkpoint": "zeros"})

    @jax.jit
    def rollout(rng):
        obs, state = env.reset(rng)

        def step(carry, _):
            state, rng = carry
            rng, act_rng, step_rng = jax.random.split(rng, 3)
            actions = {a: jax.random.randint(jax.random.fold_in(act_rng, i), (), 0, 6)
                       for i, a in enumerate(env.agents)}
            obs, state, reward, done, info = env.step(step_rng, state, actions)
            return (state, rng), reward["agent_0"]

        _, rewards = jax.lax.scan(step, (state, rng), None, length=32)
        return rewards

    rewards = rollout(jax.random.PRNGKey(1))
    assert rewards.shape == (32,)
    print("test_jit_rollout passed")


if __name__ == "__main__":
    test_zeros_baseline()
    test_jit_rollout()
    print("All tests passed")
