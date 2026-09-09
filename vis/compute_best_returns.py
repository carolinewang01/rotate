#!/usr/bin/env python
"""Compute, save, and use the best observed unnormalized returns per heldout agent.

Stored metrics are normalized by per-agent bounds; this unnormalizes via
value * (upper - lower) + lower, takes the max across methods, then renormalizes
as unnormalized / best_return. Best returns are floored at each agent's original
upper bound so results never look worse than under the original normalization.
"""
import os
import numpy as np
import json
from typing import Dict, List, Tuple

from common.save_load_utils import load_train_run
from common.plot_utils import get_metric_names
from vis.plot_globals import TASK_TO_ENV_NAME, RESULTS_DIR, get_heldout_agents


def get_original_performance_bounds(task_name: str) -> Dict[str, List[List[float]]]:
    """Return {metric_name: [[lower, upper] per heldout agent]}."""
    task_config_path = f"open_ended_training/configs/task/{task_name}.yaml"
    heldout_agents_dict = get_heldout_agents(task_name, task_config_path)
    
    agent_bounds = []
    for agent_name, agent_dict in heldout_agents_dict.items():
        bounds = agent_dict[3]  # The performance bounds are at index 3
        agent_bounds.append((agent_name, bounds))
        
    metric_bounds = {}
    for _, bounds in agent_bounds:
        for metric_name, bound_values in bounds.items():
            if metric_name not in metric_bounds:
                metric_bounds[metric_name] = []
            metric_bounds[metric_name].append(bound_values)
    
    return metric_bounds


def extract_returns_for_method(eval_metrics_dir: str, env_name: str, 
                               is_oel_method: bool, task_name: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return {metric_name: (mean_returns, seed_indices, iter_indices)}, each of
    shape (num_heldout_agents,); metrics are unnormalized via per-agent bounds
    first. iter_indices is None-valued for non-OEL methods."""
    print(f"Processing {eval_metrics_dir} (OEL method: {is_oel_method})")
    
    eval_metrics = load_train_run(eval_metrics_dir)
    metric_names = get_metric_names(env_name)
    
    if not metric_names:
        raise ValueError(f"No metric names found for environment {env_name}")
    
    task_config_path = f"open_ended_training/configs/task/{task_name}.yaml"
    heldout_agents_dict = get_heldout_agents(task_name, task_config_path)
    
    agent_performance_bounds = []
    for agent_name, agent_dict in heldout_agents_dict.items():
        bounds = agent_dict[3]  # The performance bounds are at index 3
        agent_performance_bounds.append((agent_name, bounds))
    
    print(f"Found performance bounds for {len(agent_performance_bounds)} heldout agents")
    
    returns_per_heldout_agent = {}
    
    for metric_name in metric_names:
        if metric_name not in eval_metrics:
            print(f"Warning: Metric {metric_name} not found in evaluation metrics")
            continue
        
        data = eval_metrics[metric_name]
        unnormalized_data = np.copy(data)
        if unnormalized_data.max() > 10:
            raise ValueError(f"Unnormalized data at {eval_metrics_dir} has values greater than 10.")
        
        if is_oel_method:
            if len(data.shape) != 5:
                print(f"Warning: Expected OEL data shape of 5 dimensions but got {len(data.shape)} dimensions")
                continue
            
            num_heldout_agents = data.shape[2]
            
            if num_heldout_agents != len(agent_performance_bounds):
                print(f"Warning: Number of heldout agents in data ({num_heldout_agents}) "
                        f"doesn't match number of agents with bounds ({len(agent_performance_bounds)})")
            
            for h in range(min(num_heldout_agents, len(agent_performance_bounds))):
                agent_name, bounds = agent_performance_bounds[h]
                if metric_name in bounds:
                    lower_bd, upper_bd = bounds[metric_name]
                    unnormalized_data[:, :, h, :, :] = data[:, :, h, :, :] * (upper_bd - lower_bd) + lower_bd
            
            # Shape: (num_seeds, num_oel_iter, num_heldout_agents, num_eval_episodes)
            mean_data_per_episode = unnormalized_data.mean(axis=-1)
            # Shape: (num_seeds, num_oel_iter, num_heldout_agents)
            mean_data_over_episodes = mean_data_per_episode.mean(axis=-1)

            # Resulting shape for mean_returns, best_seed_indices, best_iter_indices: (num_heldout_agents,)
            mean_returns = np.zeros(num_heldout_agents)
            best_seed_indices = np.zeros(num_heldout_agents, dtype=int)
            best_iter_indices = np.zeros(num_heldout_agents, dtype=int)

            for h_idx in range(num_heldout_agents):
                # mean_data_over_episodes[:, :, h_idx] has shape (num_seeds, num_oel_iter)
                seed_idx, iter_idx = np.unravel_index(
                    np.argmax(mean_data_over_episodes[:, :, h_idx]),
                    mean_data_over_episodes[:, :, h_idx].shape
                )
                mean_returns[h_idx] = mean_data_over_episodes[seed_idx, iter_idx, h_idx]
                best_seed_indices[h_idx] = seed_idx
                best_iter_indices[h_idx] = iter_idx
        
        elif len(data.shape) == 4:
            num_heldout_agents = data.shape[1]
            
            if num_heldout_agents != len(agent_performance_bounds):
                print(f"Warning: Number of heldout agents in data ({num_heldout_agents}) "
                        f"doesn't match number of agents with bounds ({len(agent_performance_bounds)})")
            
            for h in range(min(num_heldout_agents, len(agent_performance_bounds))):
                agent_name, bounds = agent_performance_bounds[h]
                if metric_name in bounds:
                    lower_bd, upper_bd = bounds[metric_name]
                    print(f"Unnormalizing agent {h} ({agent_name}) using bounds: [{lower_bd}, {upper_bd}]")
                    
                    unnormalized_data[:, h, :, :] = data[:, h, :, :] * (upper_bd - lower_bd) + lower_bd
            
            # Shape: (num_seeds, num_heldout_agents, num_eval_episodes)
            mean_data_per_episode = unnormalized_data.mean(axis=-1)
            # Shape: (num_seeds, num_heldout_agents)
            mean_data_over_episodes = mean_data_per_episode.mean(axis=-1)

            # Resulting shape for mean_returns, best_seed_indices: (num_heldout_agents,)
            mean_returns = np.zeros(num_heldout_agents)
            best_seed_indices = np.zeros(num_heldout_agents, dtype=int)
            best_iter_indices = np.full(num_heldout_agents, None, dtype=object)

            for h_idx in range(num_heldout_agents):
                # mean_data_over_episodes[:, h_idx] has shape (num_seeds,)
                seed_idx = np.argmax(mean_data_over_episodes[:, h_idx])
                mean_returns[h_idx] = mean_data_over_episodes[seed_idx, h_idx]
                best_seed_indices[h_idx] = seed_idx
        else:
            print(f"Warning: Unexpected data shape {data.shape} for {metric_name}")
            continue
        
        if metric_name == "percent_eaten" and np.any(mean_returns > 101):
            raise ValueError(f"Unnormalized percent_eaten values exceed 101%. Max value: {mean_returns.max()}")
        
        if "overcooked" in task_name and (metric_name == "returned_episode_returns" or metric_name == "base_return"):
            if np.any(mean_returns > 500):
                raise ValueError(f"Unnormalized Overcooked returns are unusually high. Max value: {mean_returns.max()}")
        
        print(f"Mean returns shape for {metric_name}: {mean_returns.shape}, values: {mean_returns}")
        returns_per_heldout_agent[metric_name] = (mean_returns, best_seed_indices, best_iter_indices)
    
    
    return returns_per_heldout_agent
    
def find_eval_metrics_dirs(base_dir: str) -> List[Dict]:
    """Return [{'dir': path, 'is_oel': bool}] for all heldout_eval_metrics dirs under base_dir."""
    eval_dirs = []
    
    for root, dirs, files in os.walk(base_dir):
        if "heldout_eval_metrics" in dirs:
            eval_metrics_dir = os.path.join(root, "heldout_eval_metrics")
            
            is_oel_method = "open_ended" in root or "oe_" in root
            
            eval_dirs.append({
                'dir': eval_metrics_dir,
                'is_oel': is_oel_method
            })
    
    return eval_dirs


def get_xp_diag_bounds(task_name: str, num_heldout_agents: int):
    """Return (metric_name, diag_returns, csv_path) from the direct-compute XP
    matrix diagonal (each teammate's dedicated-BR return), or None if the CSV
    is missing. LBF CSV is raw returns; percent_eaten = raw * 200."""
    csv_path = f"{RESULTS_DIR}/figures/heldout_xp_tables/{task_name.replace('/', '_')}_xp_raw.csv"
    if not os.path.exists(csv_path):
        print(f"Warning: XP matrix CSV not found at {csv_path}; skipping XP-diag bounds.")
        return None
    import pandas as pd
    df = pd.read_csv(csv_path, index_col=0)
    diag = np.diag(df.values)
    if len(diag) != num_heldout_agents:
        raise ValueError(f"XP diag length {len(diag)} != num heldout agents {num_heldout_agents} for {task_name}")
    if task_name == "lbf":
        return "percent_eaten", diag * 200.0, csv_path
    return "base_return", diag, csv_path


def compute_best_returns(task_name: str) -> Dict[str, List[float]]:
    """Return per-heldout-agent best returns, keyed <metric>, <metric>_method,
    <metric>_seed, <metric>_iter; floored at each agent's original upper bound."""
    task_dir = f"{RESULTS_DIR}/{task_name}"
    env_name = TASK_TO_ENV_NAME[task_name]
    
    print(f"Searching for evaluation metrics in {task_dir}...")
    eval_metrics_dirs = find_eval_metrics_dirs(task_dir)
    
    if not eval_metrics_dirs:
        raise ValueError(f"No evaluation metrics found for task {task_name}")
    
    print(f"Found {len(eval_metrics_dirs)} evaluation directories.")
    
    original_bounds = get_original_performance_bounds(task_name)
    print(f"Original performance bounds: {original_bounds}")
    
    best_returns = {}
    best_returns_method = {}
    best_returns_seed = {}
    best_returns_iter = {}
    
    for eval_dir_info in eval_metrics_dirs:
        eval_metrics_dir = eval_dir_info['dir']
        is_oel_method = eval_dir_info['is_oel']
        
        returns_data = extract_returns_for_method(eval_metrics_dir, env_name, is_oel_method, task_name)
        
        for metric_name, (current_mean_returns, current_seed_indices, current_iter_indices) in returns_data.items():
            if metric_name not in best_returns:
                best_returns[metric_name] = current_mean_returns
                best_returns_method[metric_name] = [eval_metrics_dir] * len(current_mean_returns)
                best_returns_seed[metric_name] = current_seed_indices.astype(object)
                best_returns_iter[metric_name] = current_iter_indices.astype(object)
            else:
                for i in range(len(current_mean_returns)):
                    if current_mean_returns[i] > best_returns[metric_name][i]:
                        best_returns[metric_name][i] = current_mean_returns[i]
                        best_returns_method[metric_name][i] = eval_metrics_dir
                        best_returns_seed[metric_name][i] = current_seed_indices[i]
                        best_returns_iter[metric_name][i] = current_iter_indices[i]
    
    if not best_returns:
        raise ValueError(f"No valid returns found for any metric in task {task_name}")
    
    # XP-matrix diagonal (dedicated-BR returns) as an additional candidate source
    first_metric = next(iter(best_returns))
    xp_info = get_xp_diag_bounds(task_name, len(best_returns[first_metric]))
    if xp_info is not None:
        xp_metric, xp_diag, xp_csv_path = xp_info
        if xp_metric in best_returns:
            for i in range(len(xp_diag)):
                if xp_diag[i] > best_returns[xp_metric][i]:
                    print(f"XP diag wins for agent {i}: {best_returns[xp_metric][i]} -> {xp_diag[i]}")
                    best_returns[xp_metric][i] = xp_diag[i]
                    best_returns_method[xp_metric][i] = xp_csv_path
                    best_returns_seed[xp_metric][i] = None
                    best_returns_iter[xp_metric][i] = None
        else:
            print(f"Warning: XP diag metric {xp_metric} not among evaluated metrics {list(best_returns)}")

    for metric_name, values in best_returns.items():
        if metric_name in original_bounds:
            agent_bounds = original_bounds[metric_name]
            
            for i in range(min(len(values), len(agent_bounds))):
                original_upper_bound = agent_bounds[i][1]  # index 1 = upper bound
                if values[i] < original_upper_bound:
                    print(f"Adjusting best return for heldout agent {i} from {values[i]} to {original_upper_bound}")
                    values[i] = original_upper_bound
    
    for metric_name in best_returns:
        best_returns[metric_name] = best_returns[metric_name].tolist()
        best_returns_method[metric_name] = best_returns_method[metric_name]
        best_returns_seed[metric_name] = [int(s) if s is not None else None for s in best_returns_seed[metric_name]]
        best_returns_iter[metric_name] = [int(it) if it is not None else None for it in best_returns_iter[metric_name]]
    
    result = {}
    for metric_name in best_returns:
        result[metric_name] = best_returns[metric_name]
        result[f"{metric_name}_method"] = best_returns_method[metric_name]
        result[f"{metric_name}_seed"] = best_returns_seed[metric_name]
        result[f"{metric_name}_iter"] = best_returns_iter[metric_name]
    
    return result


def save_best_returns(task_name: str, best_returns: Dict[str, List[float]]):
    """Save the computed best returns to a file."""
    results_dir = f"{RESULTS_DIR}/{task_name}"
    os.makedirs(results_dir, exist_ok=True)
    
    output_file = os.path.join(results_dir, "best_heldout_returns.json")
    with open(output_file, "w") as f:
        json.dump(best_returns, f, indent=2)
    
    print(f"Saved best returns to {output_file}")


def load_best_returns(task_name: str) -> Dict[str, List[float]]:
    """Load the best returns for a task."""
    file_path = f"{RESULTS_DIR}/{task_name}/best_heldout_returns.json"
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return json.load(f)
    else:
        print(f"Best returns file not found for {task_name}. Computing...")
        best_returns = compute_best_returns(task_name)
        save_best_returns(task_name, best_returns)
        return best_returns


def unnormalize_data(eval_metrics: Dict[str, np.ndarray], config, task_name: str) -> Dict[str, np.ndarray]:
    '''Unnormalize the data based on the original performance bounds for each metric.'''
    task_config_path = f"open_ended_training/configs/task/{task_name}.yaml"
    heldout_agents_dict = get_heldout_agents(task_name, task_config_path)
    
    performance_bounds = {}
    for _, agent_dict in heldout_agents_dict.items():
        bounds = agent_dict[3]  # The performance bounds are at index 3
        for metric_name, bound_values in bounds.items():
            if metric_name not in performance_bounds:
                performance_bounds[metric_name] = bound_values
    
    unnormalized_metrics = {}
    for metric_name, data in eval_metrics.items():
        if metric_name in performance_bounds:
            lower_bd, upper_bd = performance_bounds[metric_name]
            unnormalized_metrics[metric_name] = data * (upper_bd - lower_bd) + lower_bd
        else:
            unnormalized_metrics[metric_name] = data
    
    return unnormalized_metrics


def renormalize_eval_metrics(eval_metrics: Dict[str, np.ndarray], 
                           task_name: str, 
                           best_returns: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
    """Unnormalize via per-agent bounds, then renormalize as unnormalized / best_return."""
    task_config_path = f"open_ended_training/configs/task/{task_name}.yaml"
    heldout_agents_dict = get_heldout_agents(task_name, task_config_path)
    
    agent_performance_bounds = []
    for agent_name, agent_dict in heldout_agents_dict.items():
        bounds = agent_dict[3]  # The performance bounds are at index 3
        agent_performance_bounds.append((agent_name, bounds))
    
    
    normalized_metrics = {}
    for metric_name, data in eval_metrics.items():
        unnormalized_data = np.copy(data)
        shape = data.shape
        
        if len(shape) == 5:  # OEL methods: (num_seeds, num_oel_iter, num_heldout_agents, num_eval_episodes, num_agents_per_game)
            num_heldout_agents = shape[2]
            heldout_dim = 2
        elif len(shape) == 4:  # Teammate generation methods: (num_seeds, num_heldout_agents, num_eval_episodes, num_agents_per_game)
            num_heldout_agents = shape[1]
            heldout_dim = 1
        else:
            print(f"Warning: Unexpected shape {shape} for {metric_name}. Keeping original data.")
            normalized_metrics[metric_name] = data
            continue
        
        if num_heldout_agents != len(agent_performance_bounds):
            print(f"Warning: Number of heldout agents in data ({num_heldout_agents}) "
                 f"doesn't match number of agents with bounds ({len(agent_performance_bounds)})")

        if metric_name not in best_returns:
            normalized_metrics[metric_name] = data
            continue
        
        if num_heldout_agents != len(best_returns[metric_name]):
            print(f"Warning: Number of heldout agents in data ({num_heldout_agents}) "
                 f"doesn't match number of best returns ({len(best_returns[metric_name])})")
        
        agents_to_process = min(num_heldout_agents, len(agent_performance_bounds), len(best_returns[metric_name]))
        
        for h in range(agents_to_process):
            agent_name, bounds = agent_performance_bounds[h]
            if metric_name in bounds:
                lower_bd, upper_bd = bounds[metric_name]
                best_return = best_returns[metric_name][h]
                
                if heldout_dim == 2:
                    temp_unnormalized = data[:, :, h, :, :] * (upper_bd - lower_bd) + lower_bd
                    if best_return > 0:
                        unnormalized_data[:, :, h, :, :] = temp_unnormalized / best_return
                    else:
                        print(f"Warning: Best return for metric {metric_name}, agent {h} is {best_return}. Cannot normalize.")
                        unnormalized_data[:, :, h, :, :] = data[:, :, h, :, :]
                
                elif heldout_dim == 1:
                    temp_unnormalized = data[:, h, :, :] * (upper_bd - lower_bd) + lower_bd
                    if best_return > 0:
                        unnormalized_data[:, h, :, :] = temp_unnormalized / best_return
                    else:
                        print(f"Warning: Best return for metric {metric_name}, agent {h} is {best_return}. Cannot normalize.")
                        unnormalized_data[:, h, :, :] = data[:, h, :, :]
        
        normalized_metrics[metric_name] = unnormalized_data
    
    return normalized_metrics


def find_all_tasks():
    """Find all available tasks in the results directory."""
    tasks = []
    results_dir = RESULTS_DIR
    if os.path.exists(results_dir):
        for item in os.listdir(results_dir):
            item_path = os.path.join(results_dir, item)
            if os.path.isdir(item_path) and item in TASK_TO_ENV_NAME:
                tasks.append(item)
            elif os.path.isdir(item_path) and item == "overcooked-v1":
                for subitem in os.listdir(item_path):
                    subitem_path = os.path.join(item_path, subitem)
                    if os.path.isdir(subitem_path):
                        task = f"overcooked-v1/{subitem}"
                        if task in TASK_TO_ENV_NAME:
                            tasks.append(task)
    return tasks


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compute, save and use best observed returns for heldout agents")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    compute_parser = subparsers.add_parser("compute", help="Compute and save best observed returns")
    compute_parser.add_argument("--tasks", nargs="+", 
                               help="List of tasks to process (e.g., lbf overcooked-v1/cramped_room). If not provided, all tasks will be processed.")
    compute_parser.add_argument("--force", action="store_true", 
                               help="Force recomputation even if best returns file exists")
    
    list_parser = subparsers.add_parser("list", help="List all available tasks")
    
    show_parser = subparsers.add_parser("show", help="Show best returns for a task")
    show_parser.add_argument("--tasks", nargs="+", 
                            help="List of tasks to show best returns for. If not provided, all tasks will be shown.")
    
    args = parser.parse_args()
    
    if args.command == "compute":
        if not args.tasks:
            tasks = find_all_tasks()
            if not tasks:
                print("No tasks found in results directory. Please specify tasks manually.")
                exit(1)
        else:
            tasks = args.tasks
        
        print(f"Processing {len(tasks)} tasks: {tasks}")
        
        for task_name in tasks:
            print(f"\nProcessing task: {task_name}")
            
            best_returns_file = f"{RESULTS_DIR}/{task_name}/best_heldout_returns.json"
            if os.path.exists(best_returns_file) and not args.force:
                print(f"Best returns file already exists for {task_name}. Use --force to recompute.")
                continue
            
            best_returns = compute_best_returns(task_name)
            save_best_returns(task_name, best_returns)
            print(f"Successfully computed and saved best returns for {task_name}")
            
            for metric_name, values in best_returns.items():
                print(f"{metric_name}: {values}")
    
    elif args.command == "list":
        tasks = find_all_tasks()
        if tasks:
            print("Available tasks:")
            for task in sorted(tasks):
                print(f"  {task}")
        else:
            print("No tasks found in results directory.")
    
    elif args.command == "show":
        if not args.tasks:
            tasks = find_all_tasks()
        else:
            tasks = args.tasks
        
        for task_name in tasks:
            print(f"Best returns for {task_name}:")
            best_returns = load_best_returns(task_name)
            for metric_name, values in best_returns.items():
                print(f"{metric_name}: {values}")
    
    else:
        parser.print_help() 