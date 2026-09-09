import os
import re
import pickle
import argparse
import jax
import numpy as np
import matplotlib.pyplot as plt

from agents.initialize_agents import initialize_actor_with_double_critic
from common.save_load_utils import load_train_run
from envs import make_env
from vis.plot_globals import SABOTAGE_LAMBDA_SWEEP_PATHS, RESULTS_DIR
from vis.plot_sabotage_histogram import (
    MAX_HISTORY_LEN,
    get_method_cache_path,
    load_or_compute_obs,
    make_jit_batch_action_dist_fn,
    analyze_sabotage_all_seeds,
    CACHE_DIR,
)


def _expand_sweep_dir(sweep_dir):
    """Scan a sweep parent directory and return {(l1, l2): saved_train_run_path}.

    Subdirectories must be named lambda1-X_lambda2-Y. The most recent timestamped
    run inside each is selected automatically.
    """
    paths = {}
    for entry in sorted(os.listdir(sweep_dir)):
        m = re.match(r"lambda1-(\d+)_lambda2-(\d+)$", entry)
        if not m:
            continue
        l1, l2 = int(m.group(1)), int(m.group(2))
        method_dir = os.path.join(sweep_dir, entry)
        subdirs = [d for d in os.listdir(method_dir) if os.path.isdir(os.path.join(method_dir, d))]
        if not subdirs:
            continue
        most_recent = max(subdirs, key=lambda d: os.path.getmtime(os.path.join(method_dir, d)))
        paths[(l1, l2)] = os.path.join(method_dir, most_recent, "saved_train_run")
    return paths


def load_or_compute_probs(filtered_obs, ckpt_paths_by_regime, batch_fn, recompute=False):
    """Load per-checkpoint cached probabilities, computing and caching only missing entries.

    Args:
        ckpt_paths_by_regime: nested dict where each value is either:
          - a string (sweep parent directory) → lambda values auto-detected via _expand_sweep_dir
          - a dict {(l1, l2): run_dir} → saved_train_run appended automatically
    Returns:
        nested dict {regime: {(l1, l2): analysis_results}}
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    all_results = {}
    for regime, regime_val in ckpt_paths_by_regime.items():
        if isinstance(regime_val, str):
            ckpt_paths = _expand_sweep_dir(regime_val)
        else:
            ckpt_paths = {k: os.path.join(v, "saved_train_run") for k, v in regime_val.items()}
        all_results[regime] = {}
        for (l1, l2), ckpt_path in ckpt_paths.items():
            cache_path = get_method_cache_path(ckpt_path)
            if not recompute and os.path.exists(cache_path):
                print(f"  Using cache: {regime} ({l1}, {l2})")
                with open(cache_path, "rb") as f:
                    all_results[regime][(l1, l2)] = pickle.load(f)
                continue
            if not os.path.exists(ckpt_path):
                print(f"  Checkpoint not found for {regime} ({l1}, {l2}) at {ckpt_path}")
                continue
            label = f"{regime} lambda1={l1} lambda2={l2}"
            teammate_out, _ = load_train_run(ckpt_path)
            result = analyze_sabotage_all_seeds(
                filtered_obs, teammate_out, label, batch_fn
            )
            with open(cache_path, "wb") as f:
                pickle.dump(result, f)
            print(f"  Cached results for {regime} ({l1}, {l2}) to {cache_path}")
            all_results[regime][(l1, l2)] = result
    return all_results


def is_per_traj(regime, path=None):
    """Per-traj variants vary lambda only and are marked by 'per-traj' or
    'traj_regret' appearing in either the display name or the sweep path."""
    text = str(regime).lower()
    if isinstance(path, str):
        text += " " + path.lower()
    return "per-traj" in text or "traj_regret" in text


def build_grid(regime_data, lambda_values, threshold=None, metric="proportion"):
    """Build an (n x n) heatmap grid; rows=lambda1, cols=lambda2.

    Args:
        metric: "proportion" → fraction of states with P(sabotage) >= threshold;
                "mean"       → mean P(sabotage) across states.
    """
    n = len(lambda_values)
    lam_idx = {v: i for i, v in enumerate(lambda_values)}
    grid = np.full((n, n), np.nan)
    for (l1, l2), results in regime_data.items():
        if l1 in lam_idx and l2 in lam_idx:
            probs = np.array(results["sabotage_probs"])
            if metric == "mean":
                grid[lam_idx[l1], lam_idx[l2]] = float(np.mean(probs))
            else:
                grid[lam_idx[l1], lam_idx[l2]] = float(np.mean(probs >= threshold))
    return grid


def build_grid_1d(regime_data, lambda_values, threshold=None, metric="proportion"):
    """Build a (1 x n) heatmap row indexed by lambda (stored as lambda2) for
    per-trajectory regimes, which vary a single lambda.

    Args:
        metric: "proportion" → fraction of states with P(sabotage) >= threshold;
                "mean"       → mean P(sabotage) across states.
    """
    n = len(lambda_values)
    lam_idx = {v: i for i, v in enumerate(lambda_values)}
    grid = np.full((1, n), np.nan)
    for (l1, l2), results in regime_data.items():
        if l2 in lam_idx:
            probs = np.array(results["sabotage_probs"])
            if metric == "mean":
                grid[0, lam_idx[l2]] = float(np.mean(probs))
            else:
                grid[0, lam_idx[l2]] = float(np.mean(probs >= threshold))
    return grid


def plot_sabotage_heatmap(all_results, lambda_values, threshold=0.99,
                          metric="proportion", per_traj_regimes=None,
                          save_path=None, save=False, show_plot=True):
    """Multi-panel heatmap of sabotage probability statistics for each regime.

    Per-state regimes are shown as a 2D heatmap over lambda1 (y) and lambda2 (x).
    Per-trajectory regimes (which vary a single lambda) are shown as a 1D
    heatmap over lambda (x).

    Args:
        all_results: nested dict {regime: {(l1, l2): analysis_results}}
        per_traj_regimes: iterable of regime names to render as a 1D heatmap.
        metric: "proportion" → fraction of states with P(sabotage) >= threshold;
                "mean"       → mean P(sabotage) across states.
    """
    per_traj_regimes = set(per_traj_regimes or [])
    regimes = list(all_results.keys())
    fig = plt.figure(figsize=(5 * len(regimes) + 0.5, 4))
    gs = fig.add_gridspec(1, len(regimes), wspace=0.05)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(regimes))]
    n = len(lambda_values)

    grids = [
        build_grid_1d(all_results[regime], lambda_values, threshold=threshold, metric=metric)
        if regime in per_traj_regimes
        else build_grid(all_results[regime], lambda_values, threshold=threshold, metric=metric)
        for regime in regimes
    ]
    all_vals = np.concatenate([g[~np.isnan(g)] for g in grids]) if any(np.any(~np.isnan(g)) for g in grids) else np.array([0.0, 1.0])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))

    for ax, regime, grid in zip(axes, regimes, grids):
        is_traj = regime in per_traj_regimes
        # per-state: aspect="equal" makes square cells; per-traj boxes are resized
        # explicitly after draw (below) so their cells match the per-state cells.
        im = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis", origin="lower",
                       aspect="auto" if is_traj else "equal")
        ax.set_xticks(range(n))
        ax.set_xticklabels(lambda_values)
        ax.set_title(regime)
        if is_traj:
            ax.set_xlabel(r"$\lambda$")
            ax.set_yticks([])
        else:
            ax.set_xlabel(r"$\lambda_2$")
            ax.set_yticks(range(n))
            ax.set_yticklabels(lambda_values)
            ax.set_ylabel(r"$\lambda_1$")
        mid = (vmin + vmax) / 2
        for i in range(grid.shape[0]):
            for j in range(n):
                val = grid[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color="white" if val > mid else "black", fontsize=9)

    if metric == "mean":
        plt.suptitle("Mean P(Sabotage) over Non-Terminal States",
                     fontsize=14, y=1.02)
    else:
        plt.suptitle(f"Proportion of Non-Terminal States with P(Sabotage) ≥ {threshold:.2f}",
                    fontsize=14, y=1.02)
    fig.subplots_adjust(wspace=0.)

    fig.canvas.draw()  # finalize axes positions (aspect="equal" shrinks/centers boxes)

    traj_idxs = [i for i, r in enumerate(regimes) if r in per_traj_regimes]
    state_idxs = [i for i, r in enumerate(regimes) if r not in per_traj_regimes]
    if traj_idxs and state_idxs:
        # Resize each per-traj (1 x n) panel so its cells are the SAME physical
        # size as the per-state cells, and stack it above a horizontal colorbar,
        # vertically centering the {grid, colorbar} block on the per-state grid.
        ps_pos = axes[state_idxs[0]].get_position()
        cell_w, cell_h = ps_pos.width / n, ps_pos.height / n
        center_y = ps_pos.y0 + ps_pos.height / 2
        traj_w, traj_h = n * cell_w, cell_h
        cbar_h, gap = 0.035, 0.16
        block_top = center_y + (traj_h + gap + cbar_h) / 2

        ps_right = ps_pos.x0 + ps_pos.width
        cbar_ax = None
        for i in traj_idxs:
            orig = axes[i].get_position()
            x0 = orig.x0 + (orig.width - traj_w) / 2
            x0 -= (x0 - ps_right) / 2  # halve the gap to the per-state panel
            axes[i].set_aspect("auto")
            axes[i].set_position([x0, block_top - traj_h, traj_w, traj_h])
            cbar_ax = fig.add_axes([x0, block_top - traj_h - gap - cbar_h,
                                    traj_w, cbar_h])
        fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    else:
        # No side-by-side per-state/per-traj mix: keep a simple colorbar below.
        pos = axes[-1].get_position()
        cbar_w = 0.7 * pos.width
        cbar_ax = fig.add_axes([pos.x0 + (pos.width - cbar_w) / 2,
                                pos.y0 - 0.24, cbar_w, 0.035])
        fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    if save:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    if show_plot:
        plt.show()
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot sabotage heatmap vs lambda1/lambda2")
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute all results and regenerate cached files")
    parser.add_argument("--threshold", type=float, default=0.9,
                        help="Threshold for P(sabotage) ≈ 1")
    parser.add_argument("--metric", type=str, default="mean",
                        choices=["proportion", "mean"],
                        help="Heatmap statistic: 'proportion' of states above threshold, or 'mean' P(sabotage)")
    parser.add_argument("--show_plots", action="store_true")
    parser.add_argument("--save_dir", type=str, default=f"{RESULTS_DIR}/figures")
    args = parser.parse_args()

    init_rng = jax.random.PRNGKey(0)
    env = make_env("simple_sabotage", env_kwargs={"max_steps": 5, "max_history_len": MAX_HISTORY_LEN})
    policy, _ = initialize_actor_with_double_critic({}, env, init_rng)
    batch_fn = make_jit_batch_action_dist_fn(policy)

    filtered_obs = load_or_compute_obs(recompute=args.recompute)
    all_results = load_or_compute_probs(
        filtered_obs, SABOTAGE_LAMBDA_SWEEP_PATHS, batch_fn, recompute=args.recompute
    )

    per_traj_regimes = {
        regime for regime, path in SABOTAGE_LAMBDA_SWEEP_PATHS.items()
        if is_per_traj(regime, path)
    }

    # For per-traj regimes only lambda2 is varied, so restrict the axis to the
    # lambda values that actually appear (lambda1 is fixed at 0 for those).
    lambda_values = sorted({
        lam
        for regime, regime_data in all_results.items()
        for (l1, l2) in regime_data
        for lam in ((l2,) if regime in per_traj_regimes else (l1, l2))
    })

    save_path = os.path.join(args.save_dir, f"sabotage_heatmap_{args.metric}.pdf")
    plot_sabotage_heatmap(
        all_results,
        lambda_values=lambda_values,
        threshold=args.threshold,
        metric=args.metric,
        per_traj_regimes=per_traj_regimes,
        save_path=save_path,
        save=True,
        show_plot=args.show_plots,
    )
