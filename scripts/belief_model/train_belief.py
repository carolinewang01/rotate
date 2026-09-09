"""Train the categorical belief model for lbf-fov-2.

The belief model is an LSTM encoder + MLP decoder that predicts the
hidden state (unmasked observation: 15 categorical components) from a
trajectory of partial observations. Training data is collected with a
uniform-random policy ("random belief").

Usage:
    python -m scripts.belief_model.train_belief
    python -m scripts.belief_model.train_belief --num_iterations 10  # smoke test

Ported from the grounded-belief codebase (Johnny Liu).
"""
import argparse
import json
import os
from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax.serialization import to_bytes
from flax.training import train_state
from tqdm import tqdm

from envs import make_env
from scripts.belief_model.belief_model import BeliefModel
from scripts.belief_model.belief_rollouts import (
    get_lbf_belief_config, collect_lbf_rollouts, collect_lbf_rollouts_with_policy,
    load_ippo_teams,
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAD_CLIP = 1.0


def make_collect_fn(env, cfg, args):
    """Build a jitted (rng, num_rollouts) -> (obs, targets) collector.

    data=random: both agents take uniform-random actions.
    data=ippo: both agents driven by a team from args.ippo_run (one of
    args.ippo_seeds, split evenly across teams per collection call).
    """
    grid_kwargs = dict(rollout_length=cfg["rollout_length"], num_food=cfg["num_food"],
                       fov=cfg["fov"], grid_size=cfg["grid_size"])
    if args.data == "random":
        return jax.jit(partial(collect_lbf_rollouts, env, **grid_kwargs),
                       static_argnames=("num_rollouts",))

    assert args.ippo_run, "--ippo_run is required with --data ippo"
    seeds = [int(s) for s in args.ippo_seeds.split(",")] if args.ippo_seeds else None
    policy, team_params_list = load_ippo_teams(args.ippo_run, env, seeds)
    print(f"Loaded {len(team_params_list)} IPPO teams from {args.ippo_run} "
          f"(seeds {seeds if seeds is not None else 'all'})")
    per_team_fns = [
        jax.jit(partial(collect_lbf_rollouts_with_policy, env, policy, tp, **grid_kwargs),
                static_argnames=("num_rollouts",))
        for tp in team_params_list
    ]

    def collect_fn(rng, num_rollouts):
        per = max(1, num_rollouts // len(per_team_fns))
        obs_chunks, tgt_chunks = [], []
        for fn in per_team_fns:
            rng, sub_rng = jax.random.split(rng)
            o, t = fn(sub_rng, num_rollouts=per)
            obs_chunks.append(o)
            tgt_chunks.append(t)
        return jnp.concatenate(obs_chunks, 0), jnp.concatenate(tgt_chunks, 0)

    return collect_fn


@jax.jit
def train_step(state, obs_batch, target_batch):
    def loss_fn(params):
        loss, aux = state.apply_fn(params, obs_batch, target_batch)
        return loss, aux
    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, aux


def train_epoch(state, obs_data, target_data, rng, batch_size):
    n = obs_data.shape[0]
    perm = jax.random.permutation(rng, n)

    num_batches = n // batch_size
    last_aux = None
    for b in range(num_batches):
        idx = perm[b * batch_size:(b + 1) * batch_size]
        state, loss, last_aux = train_step(state, obs_data[idx], target_data[idx])
    return state, loss, last_aux


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--num_iterations", type=int, default=100)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--num_rollouts", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--env", type=str, default="lbf-fov-2")
    parser.add_argument("--data", type=str, default="random", choices=["random", "ippo"])
    parser.add_argument("--ippo_run", type=str, default=None,
                        help="marl/ippo.py run dir (required with --data ippo)")
    parser.add_argument("--ippo_seeds", type=str, default=None,
                        help="comma-separated seed indices to use, e.g. '0,1,2,3,4'")
    parser.add_argument("--save_path", type=str, default=None)
    args = parser.parse_args()
    if args.save_path is None:
        suffix = "" if args.data == "random" else f"_{args.data}"
        args.save_path = os.path.join(
            _PROJECT_ROOT, "results", args.env, "belief_model",
            f"belief_model_checkpoint_{args.env}{suffix}.msgpack")

    cfg = get_lbf_belief_config(args.env)
    rng = jax.random.PRNGKey(args.seed)

    env = make_env(cfg["env_name"])
    print(f"Environment: {cfg['env_name']} (obs_dim={cfg['obs_dim']}, "
          f"num_components={cfg['num_components']})")

    model = BeliefModel(
        encoder_hidden=cfg["encoder_hidden"],
        decoder_hidden=cfg["decoder_hidden"],
        component_configs=tuple(
            ("categorical", cfg["vocab_size"], cfg["value_offset"])
            for _ in range(cfg["num_components"])
        ),
    )
    dummy_obs = jnp.zeros((1, cfg["rollout_length"], cfg["obs_dim"]), dtype=jnp.int32)
    dummy_tgt = jnp.zeros((1, cfg["rollout_length"], cfg["num_components"]), dtype=jnp.int32)
    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, dummy_obs, dummy_tgt)

    tx = optax.chain(optax.clip_by_global_norm(GRAD_CLIP), optax.adam(args.lr))
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    num_params = sum(x.size for x in jax.tree.leaves(state.params))
    print(f"Model parameters: {num_params:,}")

    print("Compiling rollout collector...")
    collect_fn = make_collect_fn(env, cfg, args)
    rng, warmup_rng = jax.random.split(rng)
    _ = collect_fn(warmup_rng, num_rollouts=2)
    print("Compilation done.\n")

    final_acc = None
    iter_bar = tqdm(range(1, args.num_iterations + 1), desc="Iterations")
    for iteration in iter_bar:
        rng, collect_rng = jax.random.split(rng)
        all_obs, all_targets = collect_fn(collect_rng, num_rollouts=args.num_rollouts)

        for _ in range(args.num_epochs):
            rng, epoch_rng = jax.random.split(rng)
            state, epoch_loss, epoch_aux = train_epoch(
                state, all_obs, all_targets, epoch_rng, args.batch_size)

        _, epoch_acc = epoch_aux
        final_acc = epoch_acc
        mean_acc = jnp.mean(epoch_acc)
        iter_bar.set_postfix(loss=f"{epoch_loss:.4f}", acc=f"{mean_acc:.4f}")
        tqdm.write(f"Iter {iteration:3d} | Loss: {epoch_loss:.4f} | Acc: {mean_acc:.4f} | "
                   f"Per-comp: [{', '.join(f'{a:.2f}' for a in epoch_acc)}]")

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "wb") as f:
        f.write(to_bytes(state.params))
    print(f"\nModel saved to {args.save_path}")

    metrics = {
        "mean_acc": float(jnp.mean(final_acc)),
        "per_component_acc": {name: float(a) for name, a in
                              zip(cfg["component_names"], final_acc)},
        "config": vars(args),
    }
    metrics_path = args.save_path.replace(".msgpack", "_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
