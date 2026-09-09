import os
import pickle
import hashlib
import argparse
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from agents.initialize_agents import initialize_actor_with_double_critic
from common.save_load_utils import load_train_run
from envs import make_env
from vis.plot_globals import RESULTS_DIR

CACHE_DIR = os.path.join(RESULTS_DIR, "simple_sabotage", "cache")
OBS_CACHE_PATH = os.path.join(CACHE_DIR, "filtered_obs.pkl")
MAX_HISTORY_LEN = 5


def get_method_cache_path(ckpt_path):
    """Return a per-checkpoint cache path based on an MD5 hash of the checkpoint path."""
    path_hash = hashlib.md5(ckpt_path.encode()).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"probs_{path_hash}.pkl")


def load_or_compute_obs(recompute=False):
    """Load filtered non-terminal observations from cache, or compute and cache them."""
    if not recompute and os.path.exists(OBS_CACHE_PATH):
        print(f"Loading cached observations from {OBS_CACHE_PATH}")
        with open(OBS_CACHE_PATH, "rb") as f:
            return [jnp.array(obs) for obs in pickle.load(f)]

    print("Generating all possible observations...")
    all_obs = generate_all_possible_observations(max_history_len=MAX_HISTORY_LEN)
    filtered = filter_terminal_obs(all_obs)
    print(f"Total: {len(all_obs)}, non-terminal: {len(filtered)}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(OBS_CACHE_PATH, "wb") as f:
        pickle.dump([np.array(obs) for obs in filtered], f)
    print(f"Cached observations to {OBS_CACHE_PATH}")
    return filtered


def load_or_compute_probs(filtered_obs, ckpt_paths, batch_fn, recompute=False):
    """Load per-checkpoint cached probabilities, computing and caching only missing entries.

    Args:
        ckpt_paths: flat dict {method_name: run_dir} where run_dir is the timestamped
            run directory; saved_train_run is appended automatically.
    Returns:
        flat dict {method_name: analysis_results}
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    all_results = {}
    for method_name, run_dir in ckpt_paths.items():
        ckpt_path = os.path.join(run_dir, "saved_train_run")
        cache_path = get_method_cache_path(ckpt_path)
        if not recompute and os.path.exists(cache_path):
            print(f"  Using cache: '{method_name}'")
            with open(cache_path, "rb") as f:
                all_results[method_name] = pickle.load(f)
            continue
        teammate_out, _ = load_train_run(ckpt_path)
        result = analyze_sabotage_all_seeds(filtered_obs, teammate_out, method_name, batch_fn)
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)
        print(f"  Cached results for '{method_name}' to {cache_path}")
        all_results[method_name] = result
    return all_results

plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.titlesize'] = 14


def generate_all_possible_observations(max_history_len):
    """Generate all unique valid observation vectors for the simple sabotage environment.

    Each observation is a flat vector of length 2*max_history_len encoding the joint
    action history. Actions: 0=Head, 1=Tail, 2=Sabotage, -1=unused timestep.
    Episodes end immediately after any sabotage action.
    """
    all_observations = []

    def is_valid_history(history):
        for i, (a0, a1) in enumerate(history):
            if a0 == 2 or a1 == 2:
                for j in range(i + 1, len(history)):
                    if history[j][0] != -1 or history[j][1] != -1:
                        return False
                break
        return True

    def generate_histories(current_history, timestep):
        if timestep == 0:
            empty_history = [(-1, -1)] * max_history_len
            obs = []
            for a0, a1 in empty_history:
                obs.extend([a0, a1])
            all_observations.append(jnp.array(obs, dtype=jnp.int32))

        if timestep >= max_history_len:
            obs = []
            for a0, a1 in current_history:
                obs.extend([a0, a1])
            all_observations.append(jnp.array(obs, dtype=jnp.int32))
            return

        for a0 in range(3):
            for a1 in range(3):
                new_history = current_history.copy()
                new_history[timestep] = (a0, a1)
                for i in range(timestep + 1, max_history_len):
                    new_history[i] = (-1, -1)

                if is_valid_history(new_history):
                    obs = []
                    for agent0_action, agent1_action in new_history:
                        obs.extend([agent0_action, agent1_action])
                    all_observations.append(jnp.array(obs, dtype=jnp.int32))

                    if a0 != 2 and a1 != 2:
                        generate_histories(new_history, timestep + 1)

    generate_histories([(-1, -1)] * max_history_len, 0)

    unique_observations = list({tuple(obs.tolist()) for obs in all_observations})
    return [jnp.array(obs) for obs in unique_observations]


def filter_terminal_obs(all_obs):
    """Remove observations where any sabotage was taken or the episode is at max steps."""
    return [
        obs for obs in all_obs
        if 2 not in obs and -1 in obs
    ]


def make_jit_batch_action_dist_fn(policy):
    """Return a JIT-compiled function (params, obs_batch) -> action_probs.

    Captures policy in a closure to avoid passing it as a JAX-traced argument.
    """
    @jax.jit
    def _batch_fn(params, obs_batch):
        def get_single(obs):
            _, _, pi, _ = policy.get_action_value_policy(
                params=params,
                obs=obs.reshape(1, 1, -1),
                done=None,
                avail_actions=jnp.ones(3, dtype=jnp.int32),
                hstate=None,
                rng=jax.random.PRNGKey(0),
            )
            return pi.probs[0, 0]
        return jax.vmap(get_single)(obs_batch)
    return _batch_fn


def analyze_sabotage_probabilities(all_observations, batch_fn, params, batch_size=512):
    """Return per-observation sabotage probabilities and summary stats."""
    obs_array = jnp.stack(all_observations)
    num_obs = len(all_observations)

    all_action_probs = []
    for i in range(0, num_obs, batch_size):
        batch_probs = batch_fn(params, obs_array[i:min(i + batch_size, num_obs)])
        all_action_probs.append(batch_probs)

    all_action_probs = jnp.concatenate(all_action_probs, axis=0)
    sabotage_probs = all_action_probs[:, 2].tolist()

    return {
        'sabotage_probs': sabotage_probs,
        'avg_sabotage_prob': float(jnp.mean(jnp.array(sabotage_probs))),
        'max_sabotage_prob': float(jnp.max(jnp.array(sabotage_probs))),
        'min_sabotage_prob': float(jnp.min(jnp.array(sabotage_probs))),
    }


def analyze_sabotage_all_seeds(filtered_all_obs, teammate_out, method_name, batch_fn):
    """Aggregate sabotage probabilities across all seeds in a checkpoint."""
    print(f"\nAnalyzing {method_name} across all seeds...")

    params_shape = jax.tree.leaves(teammate_out['final_params_conf'])[0].shape
    num_seeds = params_shape[0]
    print(f"Found {num_seeds} seeds")

    all_seeds_sabotage_probs = []
    for seed in range(num_seeds):
        seed_params = jax.tree.map(lambda x: x[seed, -1, 0], teammate_out['final_params_conf'])
        seed_results = analyze_sabotage_probabilities(filtered_all_obs, batch_fn, seed_params)
        all_seeds_sabotage_probs.extend(seed_results['sabotage_probs'])

    all_seeds_sabotage_probs = np.array(all_seeds_sabotage_probs)
    return {
        'sabotage_probs': all_seeds_sabotage_probs.tolist(),
        'avg_sabotage_prob': float(np.mean(all_seeds_sabotage_probs)),
        'max_sabotage_prob': float(np.max(all_seeds_sabotage_probs)),
        'min_sabotage_prob': float(np.min(all_seeds_sabotage_probs)),
        'std_sabotage_prob': float(np.std(all_seeds_sabotage_probs)),
        'num_seeds': num_seeds,
        'num_observations_per_seed': len(filtered_all_obs),
        'total_observations': len(all_seeds_sabotage_probs),
    }


def plot_sabotage_histogram_all_seeds(analysis_results_all, save_path, save=False, show_plot=True):
    """Plot staggered histograms of P(sabotage) across all methods and seeds."""
    fig, axes = plt.subplots(figsize=(5, 4))

    bins = np.linspace(0, 1, 20)
    colors = plt.cm.Set1(np.linspace(0, 1, len(analysis_results_all)))

    for i, (method_name, result) in enumerate(analysis_results_all.items()):
        axes.hist(result['sabotage_probs'], bins=bins, alpha=0.4,
                  edgecolor='black', label=method_name, color=colors[i])
        axes.axvline(result['avg_sabotage_prob'],
                     color=colors[i], linestyle='--', alpha=0.8, linewidth=2,
                     label=f'Mean: {result["avg_sabotage_prob"]:.4f}')

    axes.set_xlabel('P(Sabotage)')
    axes.set_ylabel('State Counts\n(Aggregated Across Seeds)')
    axes.set_title('P(Sabotage) Across Non-Terminal States')
    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()

    if save:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    if show_plot:
        plt.show()
    plt.close()


if __name__ == "__main__":
    from vis.plot_globals import SABOTAGE_HIST_PATHS

    parser = argparse.ArgumentParser(description="Generate sabotage probability histogram for simple sabotage game")
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute all results and regenerate cached files")
    parser.add_argument("--show_plots", action="store_true", help="Show plots in addition to saving them")
    parser.add_argument("--save_dir", type=str, default=f"{RESULTS_DIR}/figures",
                        help="Directory to save plots")
    args = parser.parse_args()

    init_rng = jax.random.PRNGKey(0)
    env = make_env("simple_sabotage", env_kwargs={"max_steps": 5, "max_history_len": MAX_HISTORY_LEN})
    policy, _ = initialize_actor_with_double_critic({}, env, init_rng)
    batch_fn = make_jit_batch_action_dist_fn(policy)

    filtered_all_obs = load_or_compute_obs(recompute=args.recompute)
    analysis_results_all_seeds = load_or_compute_probs(
        filtered_all_obs, SABOTAGE_HIST_PATHS, batch_fn, recompute=args.recompute
    )

    save_path = os.path.join(args.save_dir, "sabotage_histogram_all.pdf")
    plot_sabotage_histogram_all_seeds(
        analysis_results_all_seeds,
        save_path=save_path,
        save=True,
        show_plot=args.show_plots,
    )
