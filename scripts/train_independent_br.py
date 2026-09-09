'''
Independent PPO best-response (BR) vs co-trained ROTATE BR.

For a subset of ROTATE-generated teammates (LBF or Overcooked counter_circuit):
  1. Load the FIXED confederate teammate (final_params_conf) at [seed, iter].
  2. Train a fresh, independent PPO BR against that fixed teammate from scratch,
     using the SAME network architecture (MLPActorCriticPolicy) and the SAME PPO
     hyperparameters the co-trained ROTATE BR used (read from the run's
     .hydra/config.yaml), with a matched sample budget (~= the co-trained BR's
     effective env steps per open-ended iteration).
  3. Load the co-trained ROTATE BR (final_params_br) aligned index-for-index.
  4. Evaluate BOTH BRs paired with the same fixed teammate over many episodes;
     report mean + 95% bootstrap CI for the task return and a secondary metric,
     plus the gap (independent - co-trained).

Reuses repo machinery: ego_agent_training.ppo_ego.train_ppo_ego_agent (core of
ppo_br.run_br_training) with the confederate wrapped as a DummyPolicyPopulation
fixed partner; evaluation.heldout_evaluator.load_heldout_set for loading fixed
agents; common.run_episodes.run_episodes for rollouts; and
common.stat_utils.compute_aggregate_stat_and_ci_per_task for CIs.

Run from the repo root:
  conda activate oeaht
  PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 \
    python scripts/train_independent_br.py --env-key lbf --seed 0 --iters 0 \
      --num-eval-eps 128 --br-train-seeds 1
'''
import os
import json
import time
import argparse
import logging

import numpy as np
import jax
import jax.numpy as jnp

from envs import make_env
from envs.log_wrapper import LogWrapper
from ego_agent_training.ppo_ego import train_ppo_ego_agent
from ego_agent_training.utils import initialize_ego_agent
from ego_agent_training.ppo_br import DummyPolicyPopulation
from evaluation.heldout_evaluator import load_heldout_set
from common.run_episodes import run_episodes
from common.stat_utils import compute_aggregate_stat_and_ci_per_task

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class _P:
    '''Tiny logger that always prints to stdout with flush (INFO logs from
    imported modules were being swallowed).'''
    @staticmethod
    def info(msg):
        print(msg, flush=True)
    warning = info


log = _P()

RESULTS_ROOT = "results"

# Per-environment configuration. BR PPO hyperparameters and per-iter partner
# budget are taken from each run's own .hydra/config.yaml (algorithm block);
# rotate_without_pop runs as PARTNER_ALGO and receives that same algorithm
# config, so these are exactly what the co-trained BR used. The BR trains on 2
# of the 4 rollout types per update, so its effective sample budget per
# open-ended iteration is ~= TIMESTEPS_PER_ITER_PARTNER / 2 -> BR_BUDGET below.
ENVS = {
    "lbf": dict(
        ENV_NAME="lbf",
        ENV_KWARGS={},
        TASK_NAME="lbf",
        ROLLOUT_LENGTH=128,
        NUM_ITERS=30,
        ROTATE_RUN_PATH=os.path.join(
            RESULTS_ROOT, "lbf/rotate/paper/<run>/saved_train_run"),
        CONF_ACTOR_TYPE="actor_with_double_critic",
        BR_ACTOR_TYPE="mlp",
        CONF_TEST_MODE=False,
        BR_TEST_MODE=False,               # LBF mlp agents evaluated stochastically
        RETURN_METRIC="returned_episode_returns",
        SECONDARY_METRIC="percent_eaten",
        RETURN_CEILING=0.5,               # LBF force-coop: 0.5 return == 100% eaten
        BR_BUDGET=5e6,                    # TIMESTEPS_PER_ITER_PARTNER=1e7 / 2
        BR_PPO=dict(                      # matches the ROTATE run's own partner/BR config
            NUM_ENVS=16, LR=1e-4, UPDATE_EPOCHS=20, NUM_MINIBATCHES=4,
            GAMMA=0.99, GAE_LAMBDA=0.95, CLIP_EPS=0.1, ENT_COEF=0.01,
            VF_COEF=0.5, MAX_GRAD_NORM=1.0, ANNEAL_LR=True,
        ),
    ),
    "counter_circuit": dict(
        ENV_NAME="overcooked-v1",
        ENV_KWARGS={
            "layout": "counter_circuit",
            "random_obj_state": True,
            "do_reward_shaping": True,
            "reward_shaping_params": {
                "PLACEMENT_IN_POT_REW": 0.5,
                "PLATE_PICKUP_REWARD": 0.1,
                "SOUP_PICKUP_REWARD": 1.0,
                "ONION_PICKUP_REWARD": 0.1,
                "COUNTER_PICKUP_REWARD": 0,
                "COUNTER_DROP_REWARD": 0,
            },
        },
        TASK_NAME="overcooked-v1/counter_circuit",
        ROLLOUT_LENGTH=400,
        NUM_ITERS=20,
        ROTATE_RUN_PATH=os.path.join(
            RESULTS_ROOT,
            "overcooked-v1/counter_circuit/rotate/paper/<run>/saved_train_run"),
        CONF_ACTOR_TYPE="actor_with_double_critic",
        BR_ACTOR_TYPE="mlp",
        CONF_TEST_MODE=False,
        BR_TEST_MODE=True,                # Overcooked mlp agents evaluated deterministically
        RETURN_METRIC="base_return",      # unshaped task return (soup deliveries)
        SECONDARY_METRIC="returned_episode_returns",  # shaped return
        RETURN_CEILING=200.0,             # approx (best ippo base_return ~198)
        BR_BUDGET=8e6,                    # TIMESTEPS_PER_ITER_PARTNER=1.6e7 / 2
        BR_PPO=dict(                      # matches the ROTATE run's own partner/BR config
            NUM_ENVS=16, LR=1e-3, UPDATE_EPOCHS=20, NUM_MINIBATCHES=8,
            GAMMA=0.99, GAE_LAMBDA=0.95, CLIP_EPS=0.1, ENT_COEF=0.05,
            VF_COEF=0.5, MAX_GRAD_NORM=1.0, ANNEAL_LR=False,
        ),
    ),
}


def build_algorithm_config(E, total_timesteps, train_seed, num_eval_eps):
    cfg = dict(E["BR_PPO"])
    cfg.update(
        ALG="ppo_br",
        EGO_ACTOR_TYPE="mlp",              # match co-trained BR architecture exactly
        ENV_NAME=E["ENV_NAME"],
        ENV_KWARGS=E["ENV_KWARGS"],
        TASK_NAME=E["TASK_NAME"],
        ROLLOUT_LENGTH=E["ROLLOUT_LENGTH"],
        NUM_EGO_TRAIN_SEEDS=1,
        TRAIN_SEED=int(train_seed),
        TOTAL_TIMESTEPS=float(total_timesteps),
        NUM_CHECKPOINTS=6,                 # in-training eval snapshots only
        NUM_EVAL_EPISODES=int(num_eval_eps),
    )
    return cfg


def _single_agent_config(E, actor_type, ckpt_key, seed, iter_):
    return {
        f"{ckpt_key}": {
            "path": E["ROTATE_RUN_PATH"],
            "actor_type": actor_type,
            "ckpt_key": ckpt_key,
            "custom_loader": {"name": "open_ended", "type": "partner"},
            "idx_list": [[int(seed), int(iter_)]],
            "test_mode": False,
        }
    }


def load_one_agent(env, actor_type, ckpt_key, seed, iter_, rng, E):
    '''Return (policy, params, test_mode) for a single ROTATE agent at [seed, iter].
    test_mode reflects our per-env eval convention, NOT the loader config field.'''
    cfg = _single_agent_config(E, actor_type, ckpt_key, seed, iter_)
    heldout = load_heldout_set(cfg, env, E["TASK_NAME"], E["ENV_KWARGS"], rng)
    assert len(heldout) == 1, f"expected 1 agent, got {len(heldout)}"
    policy, params, _test_mode, _bounds = list(heldout.values())[0]
    tm = E["CONF_TEST_MODE"] if ckpt_key == "final_params_conf" else E["BR_TEST_MODE"]
    return policy, params, tm


def train_independent_br(env, conf_policy, conf_params, conf_test_mode, E,
                         total_timesteps, train_seed, num_eval_eps):
    '''Train a fresh MLP PPO BR against the fixed confederate. Returns
    (br_policy, br_params_single, eval_curve).'''
    cfg = build_algorithm_config(E, total_timesteps, train_seed, num_eval_eps)

    rng = jax.random.PRNGKey(cfg["TRAIN_SEED"])
    rng, init_rng, train_rng = jax.random.split(rng, 3)

    ego_policy, init_ego_params = initialize_ego_agent(cfg, env, init_rng)

    partner_params = jax.tree.map(lambda x: x[jnp.newaxis, ...], conf_params)
    partner_population = DummyPolicyPopulation(policy_cls=conf_policy,
                                               test_mode=conf_test_mode)

    out = train_ppo_ego_agent(
        config=cfg, env=env, train_rng=train_rng,
        ego_policy=ego_policy, init_ego_params=init_ego_params,
        n_ego_train_seeds=cfg["NUM_EGO_TRAIN_SEEDS"],
        partner_population=partner_population, partner_params=partner_params,
    )

    br_params = jax.tree.map(lambda x: x[0], out["final_params"])  # squeeze ego-seed dim

    # In-training eval-return curve (of RETURN_METRIC) to verify improvement.
    try:
        rets = np.asarray(out["metrics"]["eval_ep_last_info"][E["RETURN_METRIC"]])
        curve = rets.mean(axis=(0, 2, 3, 4))
        curve = curve[curve != 0.0]
    except Exception as e:  # pragma: no cover
        log.warning(f"could not extract eval curve: {e}")
        curve = np.array([])
    return ego_policy, br_params, curve


def eval_pair(env, ego_policy, ego_params, ego_test_mode,
              partner_policy, partner_params, partner_test_mode,
              num_eps, eval_seed, E):
    '''ego=agent_0, partner=agent_1. Returns per-episode (primary, secondary)
    arrays (mean over agents).'''
    rng = jax.random.PRNGKey(eval_seed)
    infos = run_episodes(
        rng, env,
        agent_0_param=ego_params, agent_0_policy=ego_policy,
        agent_1_param=partner_params, agent_1_policy=partner_policy,
        max_episode_steps=E["ROLLOUT_LENGTH"], num_eps=num_eps,
        agent_0_test_mode=ego_test_mode, agent_1_test_mode=partner_test_mode,
    )
    primary = np.asarray(infos[E["RETURN_METRIC"]]).mean(axis=-1)
    secondary = np.asarray(infos[E["SECONDARY_METRIC"]]).mean(axis=-1)
    return primary, secondary


def mean_ci(per_ep_values):
    data = np.asarray(per_ep_values).reshape(-1, 1)
    point, interval = compute_aggregate_stat_and_ci_per_task(data, "mean", True)
    return float(point.squeeze()), float(interval[0, 0]), float(interval[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-key", type=str, default="lbf", choices=list(ENVS.keys()))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=str, default="0")
    ap.add_argument("--timesteps", type=float, default=None,
                    help="override TOTAL_TIMESTEPS; default = env BR_BUDGET (matched budget)")
    ap.add_argument("--num-eval-eps", type=int, default=128)
    ap.add_argument("--br-train-seeds", type=int, default=1)
    ap.add_argument("--scan-only", action="store_true",
                    help="evaluate the co-trained BR for each --iters entry and skip "
                         "independent-BR training (used to pick which teammates to test)")
    ap.add_argument("--br-lr", type=float, default=None,
                    help="override the independent BR's PPO learning rate; used to test "
                         "whether a low co-trained LR (not the teammate) caps BR return")
    ap.add_argument("--br-ppo-override", type=str, default=None,
                    help='JSON dict merged into the BR PPO config, e.g. '
                         '\'{"LR":1e-3,"CLIP_EPS":0.1,"ENT_COEF":0.05}\'')
    ap.add_argument("--tag-suffix", type=str, default="",
                    help="appended to the output filename, to keep LR sweeps separate")
    ap.add_argument("--eval-seed", type=int, default=34957)
    ap.add_argument("--outdir", type=str,
                    default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()

    E = ENVS[args.env_key]
    if args.br_lr is not None:
        E = dict(E); E["BR_PPO"] = dict(E["BR_PPO"], LR=float(args.br_lr))
        log.info(f"BR LR overridden to {args.br_lr:.1e}")
    if args.br_ppo_override:
        ovr = json.loads(args.br_ppo_override)
        E = dict(E); E["BR_PPO"] = dict(E["BR_PPO"], **ovr)
        log.info(f"BR PPO config overridden with {ovr}")
    budget = float(args.timesteps) if args.timesteps else float(E["BR_BUDGET"])
    iters = [int(x) for x in str(args.iters).split(",") if x != ""]
    os.makedirs(args.outdir, exist_ok=True)
    params_dir = os.path.join(args.outdir, f"indep_br_params_{args.env_key}")
    os.makedirs(params_dir, exist_ok=True)

    log.info(f"env={args.env_key} devices={jax.devices()} budget={budget:.2e} "
             f"eval_eps={args.num_eval_eps} br_seeds={args.br_train_seeds}")
    env = LogWrapper(make_env(E["ENV_NAME"], E["ENV_KWARGS"]))
    load_rng = jax.random.PRNGKey(12345)

    rows = []
    for it in iters:
        t0 = time.time()
        log.info(f"=== {args.env_key} teammate seed={args.seed} iter={it} ===")
        load_rng, r1, r2 = jax.random.split(load_rng, 3)
        conf_policy, conf_params, conf_tm = load_one_agent(
            env, E["CONF_ACTOR_TYPE"], "final_params_conf", args.seed, it, r1, E)
        cobr_policy, cobr_params, cobr_tm = load_one_agent(
            env, E["BR_ACTOR_TYPE"], "final_params_br", args.seed, it, r2, E)

        cobr_ret, cobr_sec = eval_pair(
            env, cobr_policy, cobr_params, cobr_tm,
            conf_policy, conf_params, conf_tm, args.num_eval_eps, args.eval_seed, E)
        cobr_ret_m, cobr_sec_m = mean_ci(cobr_ret), mean_ci(cobr_sec)
        log.info(f"  co-trained BR: return {cobr_ret_m[0]:.4f} "
                 f"[{cobr_ret_m[1]:.4f},{cobr_ret_m[2]:.4f}]  sec {cobr_sec_m[0]:.3f}")

        if args.scan_only:
            rows.append(dict(
                env=args.env_key, seed=args.seed, iter=it, num_eval_eps=args.num_eval_eps,
                return_metric=E["RETURN_METRIC"], secondary_metric=E["SECONDARY_METRIC"],
                cotrained_return_mean=cobr_ret_m[0], cotrained_return_ci_lo=cobr_ret_m[1],
                cotrained_return_ci_hi=cobr_ret_m[2], cotrained_secondary_mean=cobr_sec_m[0],
            ))
            continue

        indep_rets, indep_secs = [], []
        for s in range(args.br_train_seeds):
            train_seed = 1000 * (s + 1) + it
            log.info(f"  training independent BR (train_seed={train_seed}, "
                     f"budget={budget:.2e}) ...")
            br_policy, br_params, curve = train_independent_br(
                env, conf_policy, conf_params, conf_tm, E, budget,
                train_seed, args.num_eval_eps)
            if curve.size:
                log.info(f"    in-training eval-return curve: "
                         f"{np.array2string(curve, precision=3)}")
            ret, sec = eval_pair(
                env, br_policy, br_params, E["BR_TEST_MODE"],
                conf_policy, conf_params, conf_tm, args.num_eval_eps, args.eval_seed, E)
            indep_rets.append(ret)
            indep_secs.append(sec)
            pfile = os.path.join(params_dir,
                                 f"indep_br_seed{args.seed}_iter{it}_ts{s}.npz")
            np.savez(pfile, **{f"leaf_{i}": np.asarray(v)
                               for i, v in enumerate(jax.tree.leaves(br_params))})

        indep_ret_all = np.concatenate(indep_rets)
        indep_sec_all = np.concatenate(indep_secs)
        indep_ret_m, indep_sec_m = mean_ci(indep_ret_all), mean_ci(indep_sec_all)
        gap = indep_ret_m[0] - cobr_ret_m[0]
        rel = (gap / cobr_ret_m[0] * 100.0) if cobr_ret_m[0] != 0 else float("nan")
        log.info(f"  independent BR: return {indep_ret_m[0]:.4f} "
                 f"[{indep_ret_m[1]:.4f},{indep_ret_m[2]:.4f}]  sec {indep_sec_m[0]:.3f}")
        log.info(f"  RETURN GAP (indep - cotrained) = {gap:+.4f} ({rel:+.1f}%) "
                 f"[{time.time()-t0:.1f}s]")

        rows.append(dict(
            env=args.env_key, seed=args.seed, iter=it, budget_timesteps=budget,
            num_eval_eps=args.num_eval_eps, br_train_seeds=args.br_train_seeds,
            return_metric=E["RETURN_METRIC"], secondary_metric=E["SECONDARY_METRIC"],
            cotrained_return_mean=cobr_ret_m[0], cotrained_return_ci_lo=cobr_ret_m[1],
            cotrained_return_ci_hi=cobr_ret_m[2],
            cotrained_secondary_mean=cobr_sec_m[0],
            independent_return_mean=indep_ret_m[0], independent_return_ci_lo=indep_ret_m[1],
            independent_return_ci_hi=indep_ret_m[2],
            independent_secondary_mean=indep_sec_m[0],
            return_gap=gap, return_gap_pct=rel,
            # per-training-seed means: the independent BR's replication unit is the
            # training seed, so the episode-level CI above understates its spread.
            independent_return_per_seed=[float(np.mean(r)) for r in indep_rets],
        ))

    tag = f"{args.env_key}_seed{args.seed}_iters{'-'.join(str(i) for i in iters)}_ts{budget:.0e}{args.tag_suffix}"
    if args.scan_only:
        tag = f"scan_cotrained_br_{args.env_key}_seed{args.seed}"
    jpath = os.path.join(args.outdir, f"indep_br_results_{tag}.json")
    with open(jpath, "w") as f:
        json.dump(rows, f, indent=2)
    cpath = os.path.join(args.outdir, f"indep_br_results_{tag}.csv")
    if rows:
        keys = list(rows[0].keys())
        with open(cpath, "w") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")
    log.info(f"wrote {jpath}")
    log.info(f"wrote {cpath}")

    print(f"\n==== SUMMARY {args.env_key} ({E['RETURN_METRIC']} mean [95% CI]) ====")
    if args.scan_only:
        print(f"{'iter':>4} | {'co-trained BR':>28}")
        for r in rows:
            print(f"{r['iter']:>4} | {r['cotrained_return_mean']:.4f} "
                  f"[{r['cotrained_return_ci_lo']:.4f},{r['cotrained_return_ci_hi']:.4f}]")
        return
    print(f"{'iter':>4} | {'co-trained BR':>28} | {'independent BR':>28} | {'gap':>9}")
    for r in rows:
        print(f"{r['iter']:>4} | "
              f"{r['cotrained_return_mean']:.4f} "
              f"[{r['cotrained_return_ci_lo']:.4f},{r['cotrained_return_ci_hi']:.4f}] | "
              f"{r['independent_return_mean']:.4f} "
              f"[{r['independent_return_ci_lo']:.4f},{r['independent_return_ci_hi']:.4f}] | "
              f"{r['return_gap']:+.4f}")


if __name__ == "__main__":
    main()
