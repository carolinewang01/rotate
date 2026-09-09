import os
import numpy as np

import pickle
from common.plot_utils import get_metric_names
from common.save_load_utils import load_train_run
from common.stat_utils import compute_aggregate_stat_and_ci_per_task, compute_aggregate_stat_and_ci
from vis.plot_globals import (TASK_TO_ENV_NAME, GLOBAL_HELDOUT_CONFIG, HELDOUT_CURVES_CACHE_FILENAME,
                              get_heldout_agents)

from vis.compute_best_returns import load_best_returns, renormalize_eval_metrics, unnormalize_data


def resolve_eval_dir(results_dir, task_name, method_subpath):
    '''Return the heldout_eval_metrics/ dir of the most recent run under
    results_dir/task_name/method_subpath. Run dirs without heldout eval output are
    ignored: an in-progress or eval-less run is often the newest one, and picking it
    would either crash the load or silently drop the method from the plot.'''
    method_dir = f"{results_dir}/{task_name}/{method_subpath}"
    candidates = []
    for d in os.listdir(method_dir):
        eval_dir = os.path.join(method_dir, d, "heldout_eval_metrics")
        if os.path.isdir(eval_dir) and os.listdir(eval_dir):
            candidates.append(d)
    if not candidates:
        raise FileNotFoundError(f"No run with heldout_eval_metrics/ under {method_dir}")
    most_recent = max(candidates, key=lambda d: os.path.getmtime(os.path.join(method_dir, d)))
    return os.path.join(method_dir, most_recent, "heldout_eval_metrics/")


def concat_eval_metrics_along_seeds(per_run_metrics):
    '''Merge the heldout eval metrics of >=2 runs by concatenating each metric array
    along the seed axis (axis 0). All runs must agree on every non-seed dimension
    (heldout agents, eval episodes, num_agents_per_game and -- for OEL methods -- the
    OEL-iteration axis). Only metrics present in every run are kept.'''
    common_keys = set(per_run_metrics[0].keys())
    for m in per_run_metrics[1:]:
        common_keys &= set(m.keys())
    merged = {}
    for k in per_run_metrics[0].keys():
        if k not in common_keys:
            print(f"WARNING: metric '{k}' missing from some runs; dropping it from the merge")
            continue
        arrays = [np.asarray(m[k]) for m in per_run_metrics]
        tail_shapes = {a.shape[1:] for a in arrays}
        if len(tail_shapes) != 1:
            raise ValueError(
                f"Cannot merge metric '{k}': non-seed dims differ across runs: "
                f"{[a.shape for a in arrays]}")
        merged[k] = np.concatenate(arrays, axis=0)
    return merged


def load_results_for_task(task_name, results_dir, method_dict, cache_filename,
                          load_from_cache: bool = True, renormalize_metrics: bool = True):
    '''Loads the latest results for the given task, and caches the computed statistics.
    If the cache does not exist or load_from_cache is False, the results are computed and saved to the cache.

    A method_dict key is either a single run subpath, or a tuple of run subpaths whose
    heldout eval metrics are concatenated along the seed axis before aggregation. The
    tuple form is how a method run in several seed batches is plotted as one method,
    e.g. two 3-seed run directories -> 3 + 3 = 6 seeds.
    '''
    env_name = TASK_TO_ENV_NAME[task_name]

    best_returns = None
    if renormalize_metrics:
        best_returns = load_best_returns(task_name)
        print(f"Loaded best returns for {task_name}: {best_returns}")

    results = {}
    for method_key, (method_type, display_name) in method_dict.items():
        method_subpaths = [method_key] if isinstance(method_key, str) else list(method_key)
        try:
            eval_dirs = [resolve_eval_dir(results_dir, task_name, sp) for sp in method_subpaths]
            method_eval_dir = eval_dirs[0]  # first run: cache location and normalization anchor
            cache_file_path = os.path.join(method_eval_dir, cache_filename)

            if renormalize_metrics:
                cache_file_path = cache_file_path.replace('.pkl', '_renormalized.pkl')
            # Distinct cache per merge, so it can never collide with the single-run cache
            if len(eval_dirs) > 1:
                cache_file_path = cache_file_path.replace('.pkl', f'_merged{len(eval_dirs)}runs.pkl')

            summary_data = None
            if load_from_cache and os.path.exists(cache_file_path):
                try:
                    with open(cache_file_path, 'rb') as f:
                        summary_data = pickle.load(f)
                    print(f"Loaded cached results for {display_name} from {cache_file_path}")
                except Exception as e:
                    print(f"Error loading cache for {display_name} from {cache_file_path}: {e}. Recomputing.")
                    summary_data = None

            if summary_data is None:
                print(f"Cache not found or load_from_cache=False for {display_name}. Computing metrics...")
                per_run_metrics = [load_train_run(d) for d in eval_dirs]
                if len(per_run_metrics) > 1:
                    eval_metrics = concat_eval_metrics_along_seeds(per_run_metrics)
                    num_seeds = np.asarray(eval_metrics[list(eval_metrics)[0]]).shape[0]
                    print(f"Merged {len(per_run_metrics)} runs of {display_name} along the seed "
                          f"axis ({method_subpaths}) -> {num_seeds} seeds")
                else:
                    eval_metrics = per_run_metrics[0]

                if renormalize_metrics and best_returns:
                    print(f"Renormalizing metrics for {display_name} using best observed returns")
                    eval_metrics = renormalize_eval_metrics(eval_metrics, task_name, best_returns)

                if cache_filename == HELDOUT_CURVES_CACHE_FILENAME:
                    summary_data = heldout_learning_curves(
                        GLOBAL_HELDOUT_CONFIG, eval_metrics, get_metric_names(env_name)
                    )
                else:
                    summary_data = heldout_metrics_per_agent(
                        GLOBAL_HELDOUT_CONFIG, eval_metrics, get_metric_names(env_name),
                        oel_method=True if method_type == "open_ended" else False
                    )
                if not os.path.exists(method_eval_dir):
                    os.makedirs(method_eval_dir, exist_ok=True)

                with open(cache_file_path, 'wb') as f:
                    pickle.dump(summary_data, f)
                print(f"Saved computed results for {display_name} to {cache_file_path}")

            results[display_name] = summary_data
        except Exception as e:
            print(f"WARNING: Skipping method '{display_name}' for task '{task_name}': {e}")
            continue
    return results

def heldout_metrics_per_agent(config, eval_metrics, metric_names: tuple, 
                              oel_method: bool):
    '''Treat the first two dimensions of eval_metrics as (seeds, iters, ...) dimensions.
    Computes the aggregate stat and CI for the last iteration of OEL, for each heldout agent.
    '''
    num_heldout_agents = eval_metrics[metric_names[0]].shape[-3]

    summary_data = {}
    aggregate_stat = config["global_heldout_settings"]["AGGREGATE_STAT"]
    
    for metric_name in metric_names:
        # Bootstrap unit is the training seed, and each heldout teammate is a task: a
        # different teammate induces different dynamics for the ego agent. Episodes are
        # repeat measurements of the same run, so they are averaged out rather than left
        # on the runs axis -- putting them there inflates n by NUM_EVAL_EPISODES and
        # shrinks every CI by ~sqrt(that).
        if oel_method:
            # (num_seeds, num_oel_iter, num_heldout_agents, num_eval_episodes, num_agents_per_game)
            data = eval_metrics[metric_name][:, -1].mean(axis=-1).mean(axis=-1)
        else:
            # (num_seeds, num_heldout_agents, num_eval_episodes, num_agents_per_game)
            data = eval_metrics[metric_name].mean(axis=-1).mean(axis=-1)
        # final shape (num_seeds, num_heldout_agents)

        data = np.array(data)

        point_est_per_task, interval_ests_per_task = compute_aggregate_stat_and_ci_per_task(data, aggregate_stat, return_interval_est=True)
        lower_ci_per_task = interval_ests_per_task[:, 0]
        upper_ci_per_task = interval_ests_per_task[:, 1]


        point_est_all, interval_ests_all = compute_aggregate_stat_and_ci(data, aggregate_stat, return_interval_est=True)
        lower_ci_all = interval_ests_all[0]
        upper_ci_all = interval_ests_all[1]

        summary_data[metric_name] = {
            f"overall_{aggregate_stat}": point_est_all,
            "overall_lower_ci": lower_ci_all,
            "overall_upper_ci": upper_ci_all,
            f"{aggregate_stat}_per_agent": point_est_per_task,
            "per_agent_lower_ci": lower_ci_per_task,
            "per_agent_upper_ci": upper_ci_per_task,
        }
    return summary_data


def heldout_learning_curves(config, eval_metrics, metric_names: tuple):
    '''
    Computes the aggregate stat and CI for the all iterations of OEL and for all heldout agents.
    Will not work for teammate generation methods, since they don't have OEL iterations.
    '''
    _, num_oel_iter, num_heldout_agents, _, _ = eval_metrics[metric_names[0]].shape

    summary_data = {}
    aggregate_stat = config["global_heldout_settings"]["AGGREGATE_STAT"]
    
    for metric_name in metric_names:
        summary_data[metric_name] = {
            f"overall_{aggregate_stat}": [],
            "overall_lower_ci": [],
            "overall_upper_ci": [],
            f"{aggregate_stat}_per_agent": [],
            "per_agent_lower_ci": [],
            "per_agent_upper_ci": [],
        }

        # (num_seeds, num_oel_iter, num_heldout_agents, num_eval_episodes, num_agents_per_game)
        # -> (num_seeds, num_heldout_agents) per iter; see heldout_metrics_per_agent for why
        # episodes are averaged rather than stacked onto the runs axis.
        for i in range(num_oel_iter):
            data = eval_metrics[metric_name][:, i].mean(axis=-1).mean(axis=-1)
            data = np.array(data)

            point_est_per_task, interval_ests_per_task = compute_aggregate_stat_and_ci_per_task(data, aggregate_stat, return_interval_est=True)
            lower_ci_per_task = interval_ests_per_task[:, 0]
            upper_ci_per_task = interval_ests_per_task[:, 1]


            point_est_all, interval_ests_all = compute_aggregate_stat_and_ci(data, aggregate_stat, return_interval_est=True)
            lower_ci_all = interval_ests_all[0]
            upper_ci_all = interval_ests_all[1]

            summary_data[metric_name][f"overall_{aggregate_stat}"].append(point_est_all)
            summary_data[metric_name]["overall_lower_ci"].append(lower_ci_all)
            summary_data[metric_name]["overall_upper_ci"].append(upper_ci_all)
            summary_data[metric_name][f"{aggregate_stat}_per_agent"].append(point_est_per_task)
            summary_data[metric_name]["per_agent_lower_ci"].append(lower_ci_per_task)
            summary_data[metric_name]["per_agent_upper_ci"].append(upper_ci_per_task)

    return summary_data