"""Epsilon-perturbation robustness test. Each teammate is paired with its own co-trained best
response, whose action is replaced by a uniform-random available action with probability
epsilon; sweeps epsilon and records team return. Teammates and BRs are loaded with the same
config machinery as scripts/fast_xp_matrix.py.

Usage:
    PYTHONPATH=$PWD python scripts/sabotage_analysis/perturb_robustness.py --config heldout_xp_rotate_cc \
        --num-eps 128 --epsilons 0,0.02,0.05,0.1,0.15,0.2,0.3,0.5,1.0 --out results/sabotage/rotate_cc/perturb.npz
"""
import argparse
import os
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hydra import initialize_config_dir, compose
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.heldout_evaluator import load_heldout_set
from common.run_episodes import run_episodes
from common.plot_utils import get_metric_names
from common.tree_utils import tree_stack
from agents.agent_interface import AgentPolicy


class EpsilonPerturbedPolicy(AgentPolicy):
    """Wrap a policy so it emits a uniform-random available action with probability epsilon.

    Only the emitted action is overridden; hidden-state handling is delegated to the base policy.
    epsilon is baked in statically, so each value triggers one recompile.
    """

    def __init__(self, base: AgentPolicy, epsilon: float):
        super().__init__(action_dim=base.action_dim, obs_dim=base.obs_dim)
        self.base = base
        self.epsilon = float(epsilon)

    def get_action(self, params, obs, done, avail_actions, hstate, rng,
                   aux_obs=None, env_state=None, test_mode=False):
        rng, base_rng, coin_rng, samp_rng = jax.random.split(rng, 4)
        base_act, new_hstate = self.base.get_action(
            params=params, obs=obs, done=done, avail_actions=avail_actions,
            hstate=hstate, rng=base_rng, aux_obs=aux_obs, env_state=env_state,
            test_mode=test_mode,
        )
        if self.epsilon <= 0.0:
            return base_act, new_hstate
        # Uniform over available actions: log-mask gives -inf to unavailable.
        logits = jnp.log(jnp.asarray(avail_actions, dtype=jnp.float32).reshape(-1))
        rand_act = jax.random.categorical(samp_rng, logits)  # scalar int
        rand_act = jnp.broadcast_to(rand_act, base_act.shape).astype(base_act.dtype)
        coin = jax.random.bernoulli(coin_rng, self.epsilon, shape=base_act.shape)
        action = jnp.where(coin, rand_act, base_act)
        return action, new_hstate

    def init_hstate(self, batch_size, aux_info=None):
        return self.base.init_hstate(batch_size, aux_info=aux_info)


def _idx_key(name):
    """parse a trailing '(a, b)' / '(a)' index off a heldout name for alignment."""
    m = re.search(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*$", name)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.search(r"\(\s*(-?\d+)\s*\)\s*$", name)
    if m:
        return (int(m.group(1)),)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="heldout_xp_rotate_cc",
                    help="hydra config name under evaluation/configs (no .yaml)")
    ap.add_argument("--num-eps", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--eval-seed", type=int, default=34957)
    ap.add_argument("--epsilons", default="0,0.02,0.05,0.1,0.15,0.2,0.3,0.5,1.0")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="teammate index suffixes to drop, e.g. '(0, 4)' '(0, 28)' or "
                         "'(3)' '(4)' -- used to remove collapsed/degenerate teammates.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    epsilons = [float(x) for x in args.epsilons.split(",") if x.strip() != ""]
    exclude_keys = set()
    for tok in args.exclude:
        k = _idx_key(tok if tok.strip().endswith(")") else f"({tok})")
        if k is None:
            raise ValueError(f"could not parse --exclude token {tok!r} as an index suffix")
        exclude_keys.add(k)

    cfg_dir = os.path.join(REPO_ROOT, "evaluation", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=args.config)

    env = LogWrapper(make_env(cfg["ENV_NAME"], cfg["ENV_KWARGS"]))
    task = cfg["TASK_NAME"]
    env_name = cfg["ENV_NAME"]
    rng = jax.random.PRNGKey(args.eval_seed)
    rng, r1, r2 = jax.random.split(rng, 3)

    heldout = load_heldout_set(cfg["heldout_set"][task], env, task, cfg["ENV_KWARGS"], r1)
    brs = load_heldout_set(cfg["best_response_set"][task], env, task, cfg["ENV_KWARGS"], r2)
    tm_names = list(heldout.keys())
    br_names = list(brs.keys())
    tm_vals = list(heldout.values())
    br_vals = list(brs.values())

    # Align each teammate to its co-trained BR by (seed, iter) index suffix; fall
    # back to positional pairing if suffixes are absent. Assert 1:1.
    br_by_key = {}
    for j, bn in enumerate(br_names):
        k = _idx_key(bn)
        if k is not None:
            br_by_key[k] = j
    pairs = []  # (teammate_row_i, br_row_j)
    if len(br_by_key) == len(br_names) and len(br_by_key) > 0:
        for i, tn in enumerate(tm_names):
            k = _idx_key(tn)
            if k is None or k not in br_by_key:
                raise KeyError(f"no co-trained BR for teammate '{tn}' (key {k})")
            pairs.append((i, br_by_key[k]))
    else:
        if len(tm_names) != len(br_names):
            raise ValueError(
                f"cannot positionally pair {len(tm_names)} teammates with "
                f"{len(br_names)} BRs and no index suffixes to match on")
        pairs = [(i, i) for i in range(len(tm_names))]

    if exclude_keys:
        kept = [(i, j) for (i, j) in pairs if _idx_key(tm_names[i]) not in exclude_keys]
        dropped = [tm_names[i] for (i, j) in pairs if _idx_key(tm_names[i]) in exclude_keys]
        print(f"Excluding {len(dropped)} teammate(s): {dropped}", flush=True)
        pairs = kept

    print(f"Paired {len(pairs)} teammate-BR diagonals:", flush=True)
    for (i, j) in pairs:
        print(f"  {tm_names[i]:>28s}  <->  {br_names[j]}", flush=True)

    # Homogeneous sets: one shared policy object each (expanded over idx_list).
    tm_policy = tm_vals[0][0]
    br_policy = br_vals[0][0]
    tm_test = tm_vals[0][2]
    br_test = br_vals[0][2]

    tm_param_stack = tree_stack([tm_vals[i][1] for (i, _) in pairs])
    br_param_stack = tree_stack([br_vals[j][1] for (_, j) in pairs])
    pair_tm_names = [tm_names[i] for (i, _) in pairs]
    pair_br_names = [br_names[j] for (_, j) in pairs]

    metric_names = list(get_metric_names(env_name))
    # shape: (num_epsilons, num_pairs, num_eps) per metric
    out_arrays = {m: np.zeros((len(epsilons), len(pairs), args.num_eps)) for m in metric_names}

    for e_idx, eps in enumerate(epsilons):
        perturbed_br = EpsilonPerturbedPolicy(br_policy, eps)

        def eval_pair(tm_param, br_param, key):
            return run_episodes(
                key, env,
                agent_0_param=tm_param, agent_0_policy=tm_policy,
                agent_1_param=br_param, agent_1_policy=perturbed_br,
                max_episode_steps=args.max_steps, num_eps=args.num_eps,
                agent_0_test_mode=tm_test, agent_1_test_mode=br_test,
            )

        eval_diag = jax.jit(jax.vmap(eval_pair, in_axes=(0, 0, None)))
        out = eval_diag(tm_param_stack, br_param_stack, rng)  # leaves (num_pairs, num_eps, num_agents)
        jax.block_until_ready(out)
        for m in metric_names:
            out_arrays[m][e_idx] = np.asarray(out[m]).mean(axis=-1)  # mean over agents-per-env
        # quick console summary on the primary task metric
        primary = "base_return" if "base_return" in metric_names else metric_names[0]
        cell = out_arrays[primary][e_idx]  # (num_pairs, num_eps)
        print(f"eps={eps:<5g}  mean {primary} = {cell.mean():.3f}  "
              f"(per-pair mean range {cell.mean(1).min():.2f}..{cell.mean(1).max():.2f})",
              flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        epsilons=np.array(epsilons),
        teammate_names=np.array(pair_tm_names, dtype=object),
        br_names=np.array(pair_br_names, dtype=object),
        metric_names=np.array(metric_names, dtype=object),
        **out_arrays,
    )
    print(f"Saved {args.out}  shapes: "
          + ", ".join(f"{m}={out_arrays[m].shape}" for m in metric_names), flush=True)


if __name__ == "__main__":
    main()
