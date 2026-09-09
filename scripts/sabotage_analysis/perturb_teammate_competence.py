"""Ego robustness to teammate competence: a fixed ego plays a human-proxy teammate whose action
is replaced by a uniform-random one with probability epsilon (0 = intact proxy, 1 = random
partner). Ego is agent_0 and teammate agent_1, as in evaluation/heldout_evaluator.py.

Usage:
    PYTHONPATH=$PWD python scripts/sabotage_analysis/perturb_teammate_competence.py \
        --task overcooked-v1/counter_circuit --ego rotate --heldout bc_proxy \
        --epsilons 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 --num-eps 64 --out results/sabotage/competence/rotate_cc.npz
"""
import argparse
import os
import sys

import jax
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hydra import initialize_config_dir, compose
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.heldout_evaluator import load_heldout_set, eval_egos_vs_heldouts
from evaluation.human_proxy_evaluator import load_ego_set
from common.plot_utils import get_metric_names
from common.stat_utils import compute_aggregate_stat_and_ci_per_task
from scripts.sabotage_analysis.perturb_robustness import EpsilonPerturbedPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="human_proxy_eval",
                    help="hydra config name under evaluation/configs (no .yaml)")
    ap.add_argument("--task", default="overcooked-v1/counter_circuit")
    ap.add_argument("--ego", default="rotate", help="ego_set key to evaluate")
    ap.add_argument("--heldout", default="bc_proxy", help="heldout_set key = perturbed teammate")
    ap.add_argument("--epsilons", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--num-eps", type=int, default=64)
    ap.add_argument("--eval-seed", type=int, default=34957)
    ap.add_argument("--results-root",
                    default=".",
                    help="root the config's relative results/ checkpoint paths resolve "
                         "against.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    epsilons = [float(x) for x in args.epsilons.split(",") if x.strip() != ""]

    cfg_dir = os.path.join(REPO_ROOT, "evaluation", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=args.config, overrides=[f"task={args.task}"])

    task = cfg["TASK_NAME"]
    env_name = cfg["ENV_NAME"]
    assert task == args.task, f"resolved TASK_NAME {task} != requested {args.task}"

    env = LogWrapper(make_env(env_name, cfg["ENV_KWARGS"]))
    rng = jax.random.PRNGKey(args.eval_seed)
    rng, ego_rng, tm_rng, eval_rng = jax.random.split(rng, 4)

    # --- ego (ROTATE), agent_0, vmapped over its checkpoints (seeds 0/1/2) ---
    ego_cfg = {args.ego: dict(cfg["ego_set"][task][args.ego])}
    p = ego_cfg[args.ego].get("path")
    if p is not None and not os.path.isabs(p):
        ego_cfg[args.ego]["path"] = os.path.join(args.results_root, p)
    ego_agents = load_ego_set(ego_cfg, env, ego_rng)
    ego_ckpts = ego_agents[args.ego]  # list of (policy, params, test_mode, bounds)
    ego_policy = ego_ckpts[0][0]
    ego_test_mode = ego_ckpts[0][2]
    from common.tree_utils import tree_stack
    ego_params = tree_stack([c[1] for c in ego_ckpts])
    num_egos = len(ego_ckpts)
    print(f"Ego '{args.ego}': {num_egos} checkpoint(s), test_mode={ego_test_mode}", flush=True)

    # --- teammate (human proxy), agent_1, to be perturbed ---
    tm_cfg = {args.heldout: cfg["heldout_set"][task][args.heldout]}
    heldout = load_heldout_set(tm_cfg, env, task, cfg["ENV_KWARGS"], tm_rng)
    tm_policy, tm_params, tm_test_mode, tm_bounds = heldout[args.heldout]
    print(f"Teammate '{args.heldout}': test_mode={tm_test_mode}", flush=True)

    # raw (un-normalized) returns; we report absolute base_return.
    eval_cfg = {
        "global_heldout_settings": {
            "MAX_EPISODE_STEPS": cfg["global_heldout_settings"]["MAX_EPISODE_STEPS"],
            "NORMALIZE_RETURNS": False,
        }
    }

    metric_names = list(get_metric_names(env_name))
    # (num_epsilons, num_egos, num_eps) per metric
    out_arrays = {m: np.zeros((len(epsilons), num_egos, args.num_eps)) for m in metric_names}

    for e_idx, eps in enumerate(epsilons):
        perturbed_tm = EpsilonPerturbedPolicy(tm_policy, eps)
        heldout_list = [(perturbed_tm, tm_params, tm_test_mode, tm_bounds)]
        m = eval_egos_vs_heldouts(
            eval_cfg, env, eval_rng, args.num_eps,
            ego_policy, ego_params, heldout_list, ego_test_mode,
        )  # leaves (num_egos, num_partners=1, num_eps, num_agents_per_env)
        for name in metric_names:
            arr = np.asarray(m[name])[:, 0, :, :].mean(axis=-1)  # (num_egos, num_eps)
            out_arrays[name][e_idx] = arr
        primary = "base_return" if "base_return" in metric_names else metric_names[0]
        cell = out_arrays[primary][e_idx]
        print(f"eps={eps:<4g}  mean {primary} = {cell.mean():.3f}  "
              f"(per-seed mean {', '.join(f'{v:.1f}' for v in cell.mean(1))})", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        epsilons=np.array(epsilons),
        ego=args.ego, heldout=args.heldout, task=task,
        metric_names=np.array(metric_names, dtype=object),
        **out_arrays,
    )
    print(f"Saved {args.out}", flush=True)

    # --- markdown table: pool (num_egos x num_eps) per epsilon, bootstrap CI ---
    primary = "base_return" if "base_return" in metric_names else metric_names[0]
    for name in [primary] + [x for x in metric_names if x != primary]:
        # data[num_samples, num_epsilons]; aggregate per column
        data = out_arrays[name].reshape(len(epsilons), -1).T  # (num_egos*num_eps, num_epsilons)
        pt, iv = compute_aggregate_stat_and_ci_per_task(data, "mean", return_interval_est=True)
        pt = np.asarray(pt).reshape(-1)
        iv = np.asarray(iv).reshape(len(epsilons), 2)
        print(f"\n### {args.ego} vs perturbed {args.heldout} on {task} — {name}\n")
        print("| epsilon | " + name + " (mean) | 95% CI | retention R(eps)/R(0) |")
        print("|---|---|---|---|")
        r0 = pt[0] if pt[0] != 0 else float("nan")
        for k, eps in enumerate(epsilons):
            print(f"| {eps:g} | {pt[k]:.2f} | ({iv[k,0]:.2f}, {iv[k,1]:.2f}) | {pt[k]/r0:.3f} |")


if __name__ == "__main__":
    main()
