import os
import numpy as np
import matplotlib.pyplot as plt
import argparse

from vis.process_data import load_results_for_task
from vis.plot_globals import TITLE_FONTSIZE, AXIS_LABEL_FONTSIZE, LEGEND_FONTSIZE, TASK_TO_AXIS_DISPLAY_NAME

plt.rcParams['xtick.labelsize'] = AXIS_LABEL_FONTSIZE
plt.rcParams['ytick.labelsize'] = AXIS_LABEL_FONTSIZE

def plot_single_bar_chart(results, metric_name: str, aggregate_stat_name: str,
                   plot_title: str, save: bool, savedir: str, show_plot: bool, savename: str):
    '''Plots a bar chart for a single task, metric, and aggregate stat.'''
    method_display_names = []
    y_values = []
    y_errors = []

    for display_name, method_results in results.items():
        method_display_names.append(display_name)

        stat_key = f"overall_{aggregate_stat_name}"
        point_estimate = method_results[metric_name][stat_key]
        lower_ci = method_results[metric_name]["overall_lower_ci"]
        upper_ci = method_results[metric_name]["overall_upper_ci"]

        y_values.append(point_estimate)
        y_errors.append([point_estimate - lower_ci, upper_ci - point_estimate])

    num_methods = len(method_display_names)
    x_pos = np.arange(num_methods)

    fig, ax = plt.subplots()


    y_errors_transposed = np.array(y_errors).T
    ax.bar(x_pos, y_values, yerr=y_errors_transposed, align='center', alpha=0.7, ecolor='black', capsize=10, zorder=2)

    ax.set_ylabel(f'{aggregate_stat_name.capitalize()} {metric_name.replace("_", " ").title()} (Normalized)', 
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(method_display_names, rotation=0, ha="center", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(plot_title, fontsize=TITLE_FONTSIZE)
    ax.yaxis.grid(True)
    
    plt.tight_layout()
    if save:
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        plt.savefig(os.path.join(savedir, f"{savename}.pdf"))
    if show_plot:
        plt.show()

def plot_all_tasks_bar_chart(all_task_results, metric_name: str, aggregate_stat_name: str,
                   plot_type: str, plot_title: str, save: bool, savedir: str, show_plot: bool, savename: str,
                   bar_colors: list = None, method_order: list = None):
    '''Plots a bar chart where all tasks are plotted as groups on the same bar chart.'''
    tasks = list(all_task_results.keys())
    num_tasks = len(tasks)

    # union across tasks: a method missing from one task still appears for the rest
    method_display_names = []
    for task in tasks:
        for name in all_task_results[task]:
            if name not in method_display_names:
                method_display_names.append(name)
    if method_order is not None:
        method_display_names = [m for m in method_order if m in method_display_names]
    num_methods = len(method_display_names)
    
    bar_width = min(0.8 / num_methods, 0.35)
    
    if num_tasks == 1:
        fig, ax = plt.subplots(figsize=(5, 6))
    elif num_tasks > 2:
        fig, ax = plt.subplots(figsize=(int(num_tasks * 1.8), 6))
    else:
        fig, ax = plt.subplots(figsize=(num_tasks * 1.3, 6))

    task_positions = np.arange(num_tasks)
    
    colors = bar_colors if bar_colors is not None else plt.cm.tab10(np.linspace(0, 1, int(num_methods*1.5)))
    
    for i, method_name in enumerate(method_display_names):
        y_values = []
        y_errors = []
        
        for task in tasks:
            if method_name not in all_task_results[task]:
                print(f"WARNING: Method '{method_name}' missing for task '{task}', skipping bar.")
                y_values.append(0.0)
                y_errors.append([0.0, 0.0])
                continue
            method_results = all_task_results[task][method_name]
            task_metric_name = TASK_TO_METRIC_NAME[task] if metric_name == "task_specific" else metric_name

            stat_key = f"overall_{aggregate_stat_name}"
            point_estimate = method_results[task_metric_name][stat_key]
            lower_ci = method_results[task_metric_name]["overall_lower_ci"]
            upper_ci = method_results[task_metric_name]["overall_upper_ci"]

            y_values.append(point_estimate)
            y_errors.append([point_estimate - lower_ci, upper_ci - point_estimate])
        
        x_positions = task_positions + (i - num_methods/2 + 0.5) * bar_width
        
        y_errors_transposed = np.array(y_errors).T
        
        hatch = '//' if 'per-traj' in method_name else None
        ax.bar(x_positions, y_values, width=bar_width, label=method_name,
               yerr=y_errors_transposed, alpha=0.7, color=colors[i],
               ecolor='black', capsize=5, zorder=10, hatch=hatch)
    
    task_display_names = [TASK_TO_AXIS_DISPLAY_NAME[task] for task in tasks]
    ax.set_xticks(task_positions)
    ax.set_xticklabels(task_display_names, rotation=0, ha="center", fontsize=AXIS_LABEL_FONTSIZE)

    ax.set_ylabel(f'{aggregate_stat_name.capitalize()} {metric_name.replace("_", " ").title() if metric_name != "task_specific" else "Normalized Return"}', 
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(plot_title, fontsize=TITLE_FONTSIZE)
    
    legend_fontsize = LEGEND_FONTSIZE
    ax.legend(fontsize=legend_fontsize, loc='center',
              ncols=1 if plot_type != "core" else 2,
              bbox_to_anchor=(0.74, 0.85),
              framealpha=0.8)
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    if save:
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        plt.savefig(os.path.join(savedir, f"{savename}.pdf"))
        print(f"Saved figure to {os.path.join(savedir, f'{savename}.pdf')}")
    if show_plot:
        plt.show()


if __name__ == "__main__":
    from vis.plot_globals import OE_BASELINES, TEAMMATE_GEN_BASELINES, OUR_METHOD, ABLATIONS_STATE_VS_TRAJ, ABLATIONS_POP, SUPPLEMENTAL, \
        GLOBAL_HELDOUT_CONFIG, TASK_TO_PLOT_TITLE, TASK_TO_METRIC_NAME, CACHE_FILENAME, RESULTS_DIR
    
    parser = argparse.ArgumentParser(description="Generate bar charts for visualization")
    parser.add_argument("--plot_type", type=str, default="core",
                        choices=["core", "ablations_state_vs_traj", "ablations_pop", "supplemental"],
                        help="Type of plot to generate")
    parser.add_argument("--use_original_normalization", action="store_true",
                        help="Use original normalization instead of best-returns normalization")
    parser.add_argument("--show_plots", action="store_true",
                        help="Show plots in addition to saving them")
    parser.add_argument("--save_dir", type=str, default=f"{RESULTS_DIR}/figures",
                        help="Directory to save plots")
    parser.add_argument("--tasks", nargs="+",
                        help="List of tasks to show best returns for. If not provided, all tasks will be computed.")
    parser.add_argument("--no_cache", action="store_true",
                        help="Recompute every method's summary metrics instead of reading "
                             "cached_summary_metrics_renormalized.pkl. Use this whenever the "
                             "normalization bounds may have changed since a cache was written: "
                             "otherwise one figure can mix methods normalized against different "
                             "bounds, which is not visible in the output.")
    args = parser.parse_args()
    
    if args.plot_type == "core":
        RESULTS_TO_PLOT = {
            **OUR_METHOD,
            **OE_BASELINES,
            **TEAMMATE_GEN_BASELINES
        }
    elif args.plot_type == "ablations_state_vs_traj":
        RESULTS_TO_PLOT = {
            **ABLATIONS_STATE_VS_TRAJ,
        }
    elif args.plot_type == "ablations_pop":
        RESULTS_TO_PLOT = {
            **OUR_METHOD,
            **ABLATIONS_POP,
        }
    elif args.plot_type == "supplemental":
        RESULTS_TO_PLOT = {
            **OUR_METHOD,
            **SUPPLEMENTAL
        }

    if not args.tasks:
        task_list = [
            "lbf", 
            "overcooked-v1/cramped_room",
            "overcooked-v1/asymm_advantages",
            "overcooked-v1/counter_circuit",
            "overcooked-v1/coord_ring",
            "overcooked-v1/forced_coord"
        ]
    else:
        task_list = args.tasks
    
    norm_suffix = "original_normalization" if args.use_original_normalization else "br_normalization"
    
    all_task_results = {}
    for task_name in task_list:
        try:
            task_results = load_results_for_task(
                task_name,
                RESULTS_DIR,
                RESULTS_TO_PLOT,
                CACHE_FILENAME,
                load_from_cache=not args.no_cache,
                renormalize_metrics=not args.use_original_normalization
            )
            if not task_results:
                print(f"WARNING: No results loaded for task '{task_name}', skipping.")
                continue
            all_task_results[task_name] = task_results
            metric_name = TASK_TO_METRIC_NAME[task_name]
        except Exception as e:
            print(f"WARNING: Skipping task '{task_name}': {e}")
            continue

    ALL_TASKS_PLOT_ARGS = {
        "plot_type": args.plot_type,
        "save": True,
        "savedir": args.save_dir, 
        "savename": f"all_tasks_comparison_{args.plot_type}_{norm_suffix}",
        "plot_title": "",
        "show_plot": args.show_plots
    }

    # Per-plot-type color overrides (order must match dict order in plot_globals)
    BAR_COLORS_OVERRIDE = {
        "ablations_state_vs_traj": ["tab:blue", "tab:brown", "tab:orange"],
    }
    bar_colors = BAR_COLORS_OVERRIDE.get(args.plot_type, None)

    plot_all_tasks_bar_chart(all_task_results,
                metric_name="task_specific",
                aggregate_stat_name=GLOBAL_HELDOUT_CONFIG["global_heldout_settings"]["AGGREGATE_STAT"],
                bar_colors=bar_colors,
                method_order=[display_name for (_, display_name) in RESULTS_TO_PLOT.values()],
                **ALL_TASKS_PLOT_ARGS
                )
