import os
import re
import json
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt

from common.plot_utils import get_metric_names
from common.save_load_utils import load_train_run
from vis.process_data import heldout_metrics_per_agent
from vis.compute_best_returns import load_best_returns, renormalize_eval_metrics
from vis.plot_globals import (
    TASK_TO_ENV_NAME, TASK_TO_PLOT_TITLE, TASK_TO_METRIC_NAME,
    GLOBAL_HELDOUT_CONFIG, CACHE_FILENAME, RESULTS_DIR,
    TITLE_FONTSIZE, AXIS_LABEL_FONTSIZE,
    BENCHMARK_LAMBDA_SWEEP_PATHS,
    wandb_run_path,
)

plt.rcParams['xtick.labelsize'] = AXIS_LABEL_FONTSIZE
plt.rcParams['ytick.labelsize'] = AXIS_LABEL_FONTSIZE

TASK_TO_SWEEP_PATHS = BENCHMARK_LAMBDA_SWEEP_PATHS

TRAIN_RETURN_METRIC = "Train/Ego_returned_episode_returns"


def _expand_sweep_dir(sweep_dir):
    """Scan a sweep parent directory and return {(l1, l2): method_dir}.

    Subdirectories must be named lambda1-X_lambda2-Y.
    """
    paths = {}
    for entry in sorted(os.listdir(sweep_dir)):
        m = re.match(r"lambda1-(\d+)_lambda2-(\d+)$", entry)
        if not m:
            continue
        l1, l2 = int(m.group(1)), int(m.group(2))
        paths[(l1, l2)] = os.path.join(sweep_dir, entry)
    return paths


def _find_wandb_summary(run_dir):
    """Return path to wandb-summary.json inside run_dir, or None if absent."""
    wandb_dir = os.path.join(run_dir, "wandb")
    if not os.path.exists(wandb_dir):
        return None
    for entry in os.listdir(wandb_dir):
        candidate = os.path.join(wandb_dir, entry, "files", "wandb-summary.json")
        if os.path.exists(candidate):
            return candidate
    return None


def load_sweep_results(task_name, regime_paths, cache_filename,
                       load_from_cache=True, renormalize_metrics=True):
    """Load summary metrics for each (lambda1, lambda2) entry in regime_paths.

    regime_paths: either a string (sweep parent directory whose subdirs are named
    lambda1-X_lambda2-Y, auto-detected) or a dict mapping (l1, l2) -> parent
    directory containing timestamped run subdirs.
    The most recent subdir is selected automatically, mirroring load_results_for_task.
    """
    if isinstance(regime_paths, str):
        regime_paths = _expand_sweep_dir(regime_paths)
    env_name = TASK_TO_ENV_NAME[task_name]
    metric_names = get_metric_names(env_name)

    best_returns = None
    if renormalize_metrics:
        best_returns = load_best_returns(task_name)
        print(f"Loaded best returns for {task_name}: {best_returns}")

    results = {}
    for (l1, l2), method_dir in regime_paths.items():
        subdirs = [d for d in os.listdir(method_dir) if os.path.isdir(os.path.join(method_dir, d))]
        most_recent = max(subdirs, key=lambda d: os.path.getmtime(os.path.join(method_dir, d)))
        eval_dir = os.path.join(method_dir, most_recent, "heldout_eval_metrics")
        if not os.path.exists(eval_dir):
            print(f"  Skipping lambda1={l1}, lambda2={l2}: heldout_eval_metrics not found at {eval_dir}")
            continue
        cache_path = os.path.join(eval_dir, cache_filename)
        if renormalize_metrics:
            cache_path = cache_path.replace(".pkl", "_renormalized.pkl")

        summary_data = None
        if load_from_cache and os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    summary_data = pickle.load(f)
                print(f"Loaded cache for lambda1={l1}, lambda2={l2}")
            except Exception as e:
                print(f"Failed to load cache for ({l1}, {l2}): {e}. Recomputing.")
                summary_data = None

        if summary_data is None:
            print(f"Computing metrics for lambda1={l1}, lambda2={l2} ...")
            eval_metrics = load_train_run(eval_dir)
            if renormalize_metrics and best_returns:
                eval_metrics = renormalize_eval_metrics(eval_metrics, task_name, best_returns)
            summary_data = heldout_metrics_per_agent(
                GLOBAL_HELDOUT_CONFIG, eval_metrics, metric_names, oel_method=True
            )
            with open(cache_path, "wb") as f:
                pickle.dump(summary_data, f)
            print(f"Saved cache for lambda1={l1}, lambda2={l2}")

        results[(l1, l2)] = summary_data
    return results


TRAIN_RETURN_CACHE = os.path.join(RESULTS_DIR, "figures", "train_return_wandb_cache.json")
def _fetch_train_return_from_api(run_path, cache):
    """Fetch the final train return from the wandb API, memoized in cache by run path."""
    if run_path in cache:
        return cache[run_path]
    import wandb
    run = wandb.Api().run(run_path)
    val = run.summary.get(TRAIN_RETURN_METRIC)
    cache[run_path] = float(val) if val is not None else None
    return cache[run_path]


def load_train_sweep_results(regime_paths):
    """Load final train return for each (l1, l2), from the local
    wandb-summary.json if present, else the wandb API (results are cached in
    TRAIN_RETURN_CACHE since local wandb run dirs may have been cleaned up).

    Returns {(l1, l2): float}.
    """
    if isinstance(regime_paths, str):
        regime_paths = _expand_sweep_dir(regime_paths)

    api_cache = {}
    if os.path.exists(TRAIN_RETURN_CACHE):
        with open(TRAIN_RETURN_CACHE) as f:
            api_cache = json.load(f)
    cache_size_before = len(api_cache)

    results = {}
    for (l1, l2), method_dir in regime_paths.items():
        subdirs = [d for d in os.listdir(method_dir) if os.path.isdir(os.path.join(method_dir, d))]
        if not subdirs:
            continue
        most_recent = max(subdirs, key=lambda d: os.path.getmtime(os.path.join(method_dir, d)))
        run_dir = os.path.join(method_dir, most_recent)
        val = None
        summary_path = _find_wandb_summary(run_dir)
        if summary_path is not None:
            with open(summary_path) as f:
                val = json.load(f).get(TRAIN_RETURN_METRIC)
        else:
            run_id = wandb_run_path(run_dir)
            if run_id is None:
                print(f"  No wandb summary or run id for lambda1={l1}, lambda2={l2} at {run_dir}")
                continue
            try:
                val = _fetch_train_return_from_api(run_id, api_cache)
            except Exception as e:
                print(f"  wandb API fetch failed for lambda1={l1}, lambda2={l2} ({run_id}): {e}")
                continue
        if val is None:
            print(f"  '{TRAIN_RETURN_METRIC}' missing for lambda1={l1}, lambda2={l2}")
            continue
        results[(l1, l2)] = float(val)

    if len(api_cache) > cache_size_before:
        os.makedirs(os.path.dirname(TRAIN_RETURN_CACHE), exist_ok=True)
        with open(TRAIN_RETURN_CACHE, "w") as f:
            json.dump(api_cache, f, indent=2)
    return results


def build_return_grid(sweep_results, lambda1_vals, lambda2_vals, metric_name, aggregate_stat):
    """Build a 2D array indexed by [lambda1_idx, lambda2_idx] with the aggregate return."""
    l1_idx = {v: i for i, v in enumerate(lambda1_vals)}
    l2_idx = {v: j for j, v in enumerate(lambda2_vals)}
    grid = np.full((len(lambda1_vals), len(lambda2_vals)), np.nan)
    for (l1, l2), summary in sweep_results.items():
        if l1 in l1_idx and l2 in l2_idx:
            grid[l1_idx[l1], l2_idx[l2]] = summary[metric_name][f"overall_{aggregate_stat}"]
    return grid


def build_scalar_grid(scalar_results, lambda1_vals, lambda2_vals):
    """Build a 2D array from a {(l1, l2): float} dict."""
    l1_idx = {v: i for i, v in enumerate(lambda1_vals)}
    l2_idx = {v: j for j, v in enumerate(lambda2_vals)}
    grid = np.full((len(lambda1_vals), len(lambda2_vals)), np.nan)
    for (l1, l2), val in scalar_results.items():
        if l1 in l1_idx and l2 in l2_idx:
            grid[l1_idx[l1], l2_idx[l2]] = val
    return grid


def _draw_heatmap_cell(ax, grid, lambda1_vals, lambda2_vals, vmin, vmax, fmt=".3f"):
    """Render a single heatmap cell; returns the AxesImage for colorbar use."""
    n1, n2 = len(lambda1_vals), len(lambda2_vals)
    im = ax.imshow(grid, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n2))
    ax.set_xticklabels(lambda2_vals)
    ax.set_yticks(range(n1))
    ax.set_yticklabels(lambda1_vals)
    ax.set_xlabel(r"$\lambda_2$", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel(r"$\lambda_1$", fontsize=AXIS_LABEL_FONTSIZE)
    mid = (vmin + vmax) / 2
    for i in range(n1):
        for j in range(n2):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:{fmt}}", ha="center", va="center",
                        color="white" if val > mid else "black", fontsize=9)
    return im


def _safe_range(*grids):
    """Return (vmin, vmax) over all non-NaN values across the given grids."""
    finite = [g[~np.isnan(g)] for g in grids if np.any(~np.isnan(g))]
    if not finite:
        return (0.0, 1.0)
    vals = np.concatenate(finite, axis=None)
    return (float(vals.min()), float(vals.max()))


def _eval_grid_for_task(task_name, eval_results, aggregate_stat):
    """Build the eval return grid and lambda axes for a single task."""
    lambda1_vals = sorted({l1 for (l1, _) in eval_results})
    lambda2_vals = sorted({l2 for (_, l2) in eval_results})
    metric_name = TASK_TO_METRIC_NAME[task_name]
    grid = build_return_grid(eval_results, lambda1_vals, lambda2_vals, metric_name, aggregate_stat)
    return grid, lambda1_vals, lambda2_vals


def _eval_colorbar_label(aggregate_stat):
    return f"{aggregate_stat.capitalize()} Normalized Eval Return"


def _finish_figure(fig, plot_title, save, savedir, savename, show_plot,
                   use_tight_layout=True, suptitle_y=1.01):
    if plot_title:
        fig.suptitle(plot_title, fontsize=TITLE_FONTSIZE, y=suptitle_y)
    if use_tight_layout:
        plt.tight_layout()
    if save:
        path = os.path.join(savedir, f"{savename}.pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved figure to {path}")
    if show_plot:
        plt.show()
    plt.close(fig)


def plot_eval_only(task_name, eval_results, aggregate_stat, plot_title,
                   save, savedir, savename, show_plot):
    """Plot a single eval return heatmap for one task."""
    eval_grid, lambda1_vals, lambda2_vals = _eval_grid_for_task(
        task_name, eval_results, aggregate_stat)
    eval_vmin, eval_vmax = _safe_range(eval_grid)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = _draw_heatmap_cell(ax, eval_grid, lambda1_vals, lambda2_vals, eval_vmin, eval_vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(_eval_colorbar_label(aggregate_stat), fontsize=AXIS_LABEL_FONTSIZE - 4)
    cbar.ax.tick_params(labelsize=AXIS_LABEL_FONTSIZE - 6)

    _finish_figure(fig, plot_title, save, savedir, savename, show_plot)


def plot_train_vs_eval(task_name, eval_results, train_results, aggregate_stat, plot_title,
                       save, savedir, savename, show_plot):
    """Plot train (top) and eval (bottom) return heatmaps stacked for one task."""
    eval_grid, lambda1_vals, lambda2_vals = _eval_grid_for_task(
        task_name, eval_results, aggregate_stat)
    train_grid = build_scalar_grid(train_results, lambda1_vals, lambda2_vals)

    eval_vmin, eval_vmax = _safe_range(eval_grid)
    train_vmin, train_vmax = _safe_range(train_grid)

    fig = plt.figure(figsize=(6, 10))
    gs = fig.add_gridspec(2, 1, hspace=0.35)
    ax_train = fig.add_subplot(gs[0, 0])
    ax_eval = fig.add_subplot(gs[1, 0])

    train_im = _draw_heatmap_cell(ax_train, train_grid, lambda1_vals, lambda2_vals,
                                  train_vmin, train_vmax, fmt=".1f")
    eval_im = _draw_heatmap_cell(ax_eval, eval_grid, lambda1_vals, lambda2_vals,
                                 eval_vmin, eval_vmax)
    ax_train.set_title("Train Return", fontsize=TITLE_FONTSIZE - 4)
    ax_eval.set_title("Normalized Eval Return", fontsize=TITLE_FONTSIZE - 4)

    fig.colorbar(train_im, ax=ax_train, shrink=0.8)
    fig.colorbar(eval_im, ax=ax_eval, shrink=0.8)

    _finish_figure(fig, plot_title, save, savedir, savename, show_plot,
                   use_tight_layout=False, suptitle_y=0.94)


def _plot_all_grids(task_to_grid, plot_title, save, savedir, savename, show_plot,
                    shared_colorbar, colorbar_label, fmt=".3f", ncols=3):
    """Plot one heatmap per task on a super plot.

    task_to_grid: {task: (grid, lambda1_vals, lambda2_vals)}.
    shared_colorbar: if True, all subplots share one colorbar (values comparable
        across tasks, e.g. normalized eval returns); otherwise each subplot gets
        its own colorbar (raw per-task scales, e.g. train returns).
    """
    tasks = list(task_to_grid.keys())
    n_tasks = len(tasks)
    ncols = min(ncols, n_tasks)
    nrows = int(np.ceil(n_tasks / ncols))

    if shared_colorbar:
        shared_vmin, shared_vmax = _safe_range(*[g for (g, _, _) in task_to_grid.values()])

    fig = plt.figure(figsize=(5 * ncols, 4.5 * nrows))
    gs = fig.add_gridspec(nrows, ncols, wspace=0.35, hspace=0.4)

    im = None
    axes = []
    for idx, task in enumerate(tasks):
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c])
        axes.append(ax)
        grid, lambda1_vals, lambda2_vals = task_to_grid[task]
        vmin, vmax = (shared_vmin, shared_vmax) if shared_colorbar else _safe_range(grid)
        im = _draw_heatmap_cell(ax, grid, lambda1_vals, lambda2_vals, vmin, vmax, fmt=fmt)
        title = TASK_TO_PLOT_TITLE.get(task, task).replace(" (Overcooked)", "")
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
        if not shared_colorbar:
            fig.colorbar(im, ax=ax, shrink=0.8)

    if shared_colorbar and im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.6)
        cbar.ax.yaxis.set_label_position("left")
        cbar.set_label(colorbar_label, fontsize=AXIS_LABEL_FONTSIZE - 3)

    # A colorbar spanning multiple axes is incompatible with tight_layout.
    _finish_figure(fig, plot_title, save, savedir, savename, show_plot, use_tight_layout=False)


def plot_all_eval(task_to_eval_results, aggregate_stat, plot_title,
                  save, savedir, savename, show_plot, ncols=3):
    """Plot eval return heatmaps for all tasks on one super plot (per-subplot colorbars)."""
    task_to_grid = {
        task: _eval_grid_for_task(task, results, aggregate_stat)
        for task, results in task_to_eval_results.items()
    }
    _plot_all_grids(
        task_to_grid, plot_title, save, savedir, savename, show_plot,
        shared_colorbar=False, colorbar_label=None, ncols=ncols,
    )


def plot_all_train(task_to_train_results, plot_title,
                   save, savedir, savename, show_plot, ncols=3):
    """Plot train return heatmaps for all tasks on one super plot (per-subplot colorbars)."""
    task_to_grid = {}
    for task, results in task_to_train_results.items():
        lambda1_vals = sorted({l1 for (l1, _) in results})
        lambda2_vals = sorted({l2 for (_, l2) in results})
        grid = build_scalar_grid(results, lambda1_vals, lambda2_vals)
        task_to_grid[task] = (grid, lambda1_vals, lambda2_vals)
    _plot_all_grids(
        task_to_grid, plot_title, save, savedir, savename, show_plot,
        shared_colorbar=False, colorbar_label=None, fmt=".1f", ncols=ncols,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot normalized returns heatmap vs lambda1/lambda2")
    parser.add_argument("--mode", type=str, default="eval",
                        choices=["eval", "train_vs_eval", "eval_all", "train_all"],
                        help="'eval': eval-only heatmap for one task (default). "
                             "'train_vs_eval': eval and train heatmaps for one task. "
                             "'eval_all': eval-only heatmaps for all tasks on one super plot. "
                             "'train_all': train-only heatmaps for all tasks on one super plot.")
    parser.add_argument("--task", type=str, default="overcooked-v1/cramped_room",
                        choices=list(TASK_TO_SWEEP_PATHS.keys()),
                        help="Task to visualize (ignored in 'eval_all'/'train_all' modes)")
    parser.add_argument("--use_original_normalization", action="store_true",
                        help="Use original normalization instead of best-returns normalization")
    parser.add_argument("--show_plots", action="store_true",
                        help="Show plots in addition to saving them")
    parser.add_argument("--save_dir", type=str, default=f"{RESULTS_DIR}/figures",
                        help="Directory to save plots")
    args = parser.parse_args()

    renormalize = not args.use_original_normalization
    norm_suffix = "br_normalization" if renormalize else "original_normalization"
    aggregate_stat = GLOBAL_HELDOUT_CONFIG["global_heldout_settings"]["AGGREGATE_STAT"]

    def _load_eval(task_name):
        return load_sweep_results(
            task_name, TASK_TO_SWEEP_PATHS[task_name], CACHE_FILENAME,
            load_from_cache=True, renormalize_metrics=renormalize,
        )

    if args.mode == "eval_all":
        task_to_eval_results = {
            task: _load_eval(task) for task in TASK_TO_SWEEP_PATHS
        }
        plot_all_eval(
            task_to_eval_results,
            aggregate_stat=aggregate_stat,
            plot_title=None,
            save=True,
            savedir=args.save_dir,
            savename=f"all_tasks_eval_returns_heatmap_{norm_suffix}",
            show_plot=args.show_plots,
        )
    elif args.mode == "train_all":
        task_to_train_results = {
            task: load_train_sweep_results(TASK_TO_SWEEP_PATHS[task])
            for task in TASK_TO_SWEEP_PATHS
        }
        plot_all_train(
            task_to_train_results,
            plot_title=None,
            save=True,
            savedir=args.save_dir,
            savename="all_tasks_train_returns_heatmap",
            show_plot=args.show_plots,
        )
    elif args.mode == "train_vs_eval":
        task_name = args.task
        plot_train_vs_eval(
            task_name,
            eval_results=_load_eval(task_name),
            train_results=load_train_sweep_results(TASK_TO_SWEEP_PATHS[task_name]),
            aggregate_stat=aggregate_stat,
            plot_title=TASK_TO_PLOT_TITLE[task_name].replace(" (Overcooked)", ""),
            save=True,
            savedir=args.save_dir,
            savename=f"{task_name}/returns_heatmap_train_vs_eval_{norm_suffix}",
            show_plot=args.show_plots,
        )
    else:  # "eval"
        task_name = args.task
        plot_eval_only(
            task_name,
            eval_results=_load_eval(task_name),
            aggregate_stat=aggregate_stat,
            plot_title=TASK_TO_PLOT_TITLE[task_name].replace(" (Overcooked)", ""),
            save=True,
            savedir=args.save_dir,
            savename=f"{task_name}/returns_heatmap_eval_{norm_suffix}",
            show_plot=args.show_plots,
        )
