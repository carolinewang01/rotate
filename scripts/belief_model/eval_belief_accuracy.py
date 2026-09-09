"""Score stage-1 categorical belief checkpoints on rollouts from several data distributions.

For each condition (random actions, sequential-fruit heuristics, held-out IPPO
teams), collects episode-aligned rollouts and reports per-component accuracy of
the belief model's argmax prediction, both over all steps and over masked-only
steps (components hidden from agent_0) — the masked-only number is the
information the belief actually adds beyond the visible obs.

Usage:
    python -m scripts.belief_model.eval_belief_accuracy --env lbf-fov-2 \
        --checkpoints ckpt1.msgpack ckpt2.msgpack \
        --ippo_run <run_dir> --ippo_eval_seeds 5,6
"""
import argparse
import json
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes

from agents.lbf.agent_policy_wrappers import LBFSequentialFruitPolicyWrapper
from envs import make_env
from envs.lbf import get_unmasked_obs
from scripts.belief_model.belief_model import BeliefModel
from scripts.belief_model.belief_rollouts import (
    get_lbf_belief_config, collect_lbf_rollouts, collect_lbf_rollouts_with_policy,
    load_ippo_teams,
)

EPISODE_LEN = 100  # LBF horizon; episode-aligned rollouts avoid boundary effects

GROUPS = {
    "food_pos": [0, 1, 3, 4, 6, 7],
    "food_lvl": [2, 5, 8],
    "self": [9, 10, 11],
    "mate_pos": [12, 13],
    "mate_lvl": [14],
}


def collect_seq_agent_rollouts(env, ordering_strategy, cfg, rng, num_rollouts):
    """Both agents driven by SequentialFruitAgent with the given strategy."""
    policy = LBFSequentialFruitPolicyWrapper(
        grid_size=cfg["grid_size"], num_fruits=cfg["num_food"],
        ordering_strategy=ordering_strategy, using_log_wrapper=False)

    def _single_rollout(rng):
        rng, reset_rng = jax.random.split(rng)
        obs, state = env.reset(reset_rng)
        h = [policy.init_hstate(1, aux_info={"agent_id": i}) for i in range(2)]
        d = [jnp.zeros((1, 1), dtype=bool) for _ in range(2)]

        def _step(carry, _):
            obs, state, rng, h0, h1, d0, d1 = carry
            rng, a0_rng, a1_rng, step_rng = jax.random.split(rng, 4)
            avail = env.get_avail_actions(state)
            obs_0, obs_1 = obs["agent_0"], obs["agent_1"]
            tgt_0 = get_unmasked_obs(obs_0, state, 0, cfg["num_food"], 2, cfg["fov"], cfg["grid_size"])
            act_0, h0n = policy.get_action(None, obs_0, d0, avail["agent_0"].astype(jnp.float32),
                                           h0, a0_rng, env_state=state)
            act_1, h1n = policy.get_action(None, obs_1, d1, avail["agent_1"].astype(jnp.float32),
                                           h1, a1_rng, env_state=state)
            actions = {"agent_0": act_0.squeeze(), "agent_1": act_1.squeeze()}
            next_obs, next_state, reward, done, info = env.step(step_rng, state, actions)
            return (next_obs, next_state, rng, h0n, h1n,
                    done["agent_0"].reshape(1, 1), done["agent_1"].reshape(1, 1)), (obs_0, tgt_0)

        _, (o0, t0) = jax.lax.scan(_step, (obs, state, rng, h[0], h[1], d[0], d[1]),
                                   None, length=EPISODE_LEN)
        return o0, t0

    rngs = jax.random.split(rng, num_rollouts)
    obs, tgt = jax.vmap(_single_rollout)(rngs)
    return obs, tgt


def load_stage1_model(cfg, checkpoint_path):
    """Load a stage-1 categorical BeliefModel checkpoint.

    Mirrors envs/lbf/belief_wrapper.py's load_stage1_belief_params (same
    component_configs convention: vocab_size-way categorical per component,
    offset by value_offset), returning a jitted callable over
    model.predict_probs, which yields concatenated per-component softmax
    probabilities (n, T, C*vocab_size).
    """
    component_configs = tuple(
        ("categorical", cfg["vocab_size"], cfg["value_offset"])
        for _ in range(cfg["num_components"]))
    model = BeliefModel(
        encoder_hidden=cfg["encoder_hidden"], decoder_hidden=cfg["decoder_hidden"],
        component_configs=component_configs)
    dummy_obs = jnp.zeros((1, 1, cfg["obs_dim"]), dtype=jnp.int32)
    dummy_tgt = jnp.zeros((1, 1, cfg["num_components"]), dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(0), dummy_obs, dummy_tgt)
    with open(checkpoint_path, "rb") as f:
        params = from_bytes(params, f.read())
    return jax.jit(partial(model.apply, params, method=model.predict_probs))


def score(predict_fn, obs, tgt, cfg, chunk_size=50):
    """Per-component accuracy, all steps and masked-only."""
    C = cfg["num_components"]
    V = cfg["vocab_size"]
    preds = []
    for i in range(0, obs.shape[0], chunk_size):
        p = predict_fn(obs[i:i + chunk_size])  # (n, T, C*V) concatenated softmax probs
        p = p.reshape(p.shape[0], p.shape[1], C, V)
        preds.append(np.array(p.argmax(-1)))
    pred_cat = np.concatenate(preds, 0)                            # (N, T, C)
    # Stage-1 categorical targets are indexed directly by value_offset
    # (see BeliefModel.__call__).
    true_cat = np.array(tgt) + cfg["value_offset"]
    masked = np.array(obs) != np.array(tgt)
    hit = pred_cat == true_cat

    res = {}
    for c in range(C):
        m = masked[:, :, c]
        res[c] = dict(acc_all=float(hit[:, :, c].mean()),
                      acc_masked=float(hit[:, :, c][m].mean()) if m.any() else float("nan"),
                      n_masked=int(m.sum()), frac_masked=float(m.mean()))
    for gname, idxs in GROUPS.items():
        m = masked[:, :, idxs]
        res[gname] = dict(acc_all=float(hit[:, :, idxs].mean()),
                          acc_masked=float(hit[:, :, idxs][m].mean()) if m.any() else float("nan"),
                          n_masked=int(m.sum()), frac_masked=float(m.mean()))
    m = masked
    res["MEAN"] = dict(acc_all=float(hit.mean()),
                       acc_masked=float(hit[m].mean()) if m.any() else float("nan"),
                       n_masked=int(m.sum()), frac_masked=float(m.mean()))
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env", type=str, default="lbf-fov-2")
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--ippo_run", type=str, default=None)
    parser.add_argument("--ippo_eval_seeds", type=str, default=None,
                        help="held-out team seed indices, e.g. '5,6'")
    parser.add_argument("--num_rollouts", type=int, default=20,
                        help="episodes per condition (x2 agents for random/ippo)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save_json", type=str, default=None)
    args = parser.parse_args()

    cfg = get_lbf_belief_config(args.env)
    env = make_env(cfg["env_name"])
    rng = jax.random.PRNGKey(args.seed)

    # ── Collect one dataset per condition ──────────────────────────────────
    datasets = {}
    rng, r = jax.random.split(rng)
    datasets["random"] = jax.jit(
        partial(collect_lbf_rollouts, env, rollout_length=EPISODE_LEN,
                num_food=cfg["num_food"], fov=cfg["fov"], grid_size=cfg["grid_size"]),
        static_argnames=("num_rollouts",))(r, num_rollouts=args.num_rollouts)

    for strategy in ["lexicographic", "nearest_agent", "farthest_agent"]:
        rng, r = jax.random.split(rng)
        datasets[f"seq_{strategy}"] = collect_seq_agent_rollouts(
            env, strategy, cfg, r, args.num_rollouts)

    if args.ippo_run:
        seeds = [int(s) for s in args.ippo_eval_seeds.split(",")] if args.ippo_eval_seeds else None
        policy, teams = load_ippo_teams(args.ippo_run, env, seeds)
        obs_chunks, tgt_chunks = [], []
        for tp in teams:
            rng, r = jax.random.split(rng)
            o, t = jax.jit(
                partial(collect_lbf_rollouts_with_policy, env, policy, tp,
                        rollout_length=EPISODE_LEN, num_food=cfg["num_food"],
                        fov=cfg["fov"], grid_size=cfg["grid_size"]),
                static_argnames=("num_rollouts",))(r, num_rollouts=args.num_rollouts)
            obs_chunks.append(o)
            tgt_chunks.append(t)
        datasets["ippo_heldout"] = (jnp.concatenate(obs_chunks, 0), jnp.concatenate(tgt_chunks, 0))

    # ── Score each checkpoint on each condition ────────────────────────────
    names = cfg["component_names"]
    all_results = {}
    for ckpt in args.checkpoints:
        predict_fn = load_stage1_model(cfg, ckpt)
        ckpt_name = os.path.basename(ckpt).replace(".msgpack", "")
        all_results[ckpt_name] = {}
        for cond, (obs, tgt) in datasets.items():
            res = score(predict_fn, obs, tgt, cfg)
            all_results[ckpt_name][cond] = res
            print(f"\n===== {ckpt_name} | {cond} ({obs.shape[0]} trajs x {obs.shape[1]} steps) =====")
            print(f"{'component':<12} {'acc_all':>8} {'acc_masked':>11} {'n_masked':>9} {'frac_masked':>12}")
            for c in range(cfg["num_components"]):
                r = res[c]
                print(f"{names[c]:<12} {r['acc_all']:>8.3f} {r['acc_masked']:>11.3f} "
                      f"{r['n_masked']:>9d} {r['frac_masked']:>12.3f}")
            for g in list(GROUPS) + ["MEAN"]:
                r = res[g]
                print(f"{g:<12} {r['acc_all']:>8.3f} {r['acc_masked']:>11.3f} "
                      f"{r['n_masked']:>9d} {r['frac_masked']:>12.3f}")

    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved {args.save_json}")


if __name__ == "__main__":
    main()
