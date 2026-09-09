"""Report UNNORMALIZED heldout returns (point estimate + 95% bootstrap CI) for the
core methods across all tasks, as a markdown table.

Mirrors the `plot_type core` pipeline in bar_charts.py (same methods, same task
order, same aggregate stat and bootstrap CI), except the reported values are raw
returns: we reverse the original per-agent min-max normalization instead of
renormalizing by best-observed returns. The per-task metric matches the core plot
(percent_eaten for LBF, base_return for Overcooked layouts).

Usage:
    python -m vis.unnormalized_returns_table
"""
import functools
import os

import numpy as np

from common.save_load_utils import load_train_run
from common.stat_utils import compute_aggregate_stat_and_ci
from vis.compute_best_returns import get_original_performance_bounds
from vis.process_data import resolve_eval_dir, concat_eval_metrics_along_seeds
from vis.plot_globals import (
    OE_BASELINES, TEAMMATE_GEN_BASELINES, OUR_METHOD,
    GLOBAL_HELDOUT_CONFIG, TASK_TO_METRIC_NAME, TASK_TO_ENV_NAME,
    TASK_TO_AXIS_DISPLAY_NAME, RESULTS_DIR,
)

# Same method set / order as the `core` bar chart.
RESULTS_TO_PLOT = {**OUR_METHOD, **OE_BASELINES, **TEAMMATE_GEN_BASELINES}

TASK_LIST = [
    "lbf",
    "overcooked-v1/cramped_room",
    "overcooked-v1/asymm_advantages",
    "overcooked-v1/counter_circuit",
    "overcooked-v1/coord_ring",
    "overcooked-v1/forced_coord",
]


@functools.lru_cache(maxsize=None)
def _agent_bounds(task_name, metric):
    """Per-heldout-agent [lower, upper] performance bounds for a metric.

    Cached per (task, metric) so the (expensive) heldout-agent load runs once per
    task rather than once per method. Order matches the heldout-agent axis of the
    saved eval metrics, exactly as in compute_best_returns.py.
    """
    bounds_by_metric = get_original_performance_bounds(task_name)
    return bounds_by_metric[metric]


def unnormalized_overall_stat(task_name, method_subpaths, method_type, metric, agg):
    """Raw (unnormalized) overall aggregate stat + 95% bootstrap CI for one
    (task, method), reproducing heldout_metrics_per_agent's overall computation
    but on raw returns rather than best-returns-normalized returns.

    method_subpaths holds one run subpath per seed batch; several are concatenated
    along the seed axis, exactly as load_results_for_task does for the core plot.
    """
    per_run = [load_train_run(resolve_eval_dir(RESULTS_DIR, task_name, sp))
               for sp in method_subpaths]
    eval_metrics = per_run[0] if len(per_run) == 1 else concat_eval_metrics_along_seeds(per_run)

    data = np.asarray(eval_metrics[metric], dtype=float)
    is_oel = (method_type == "open_ended")
    if is_oel:
        # (seeds, oel_iter, heldout, episodes, agents_per_game) -> last OEL iter
        data = data[:, -1]
    # now (seeds, heldout, episodes, agents_per_game)
    n_heldout = data.shape[1]

    # Reverse per-agent min-max normalization: raw = norm * (upper - lower) + lower
    bounds = _agent_bounds(task_name, metric)
    raw = np.empty_like(data)
    for h in range(n_heldout):
        lower_bd, upper_bd = bounds[h]
        raw[:, h] = data[:, h] * (upper_bd - lower_bd) + lower_bd

    # mean over agents_per_game, then flatten to (seeds*episodes, heldout)
    mat = raw.mean(axis=-1).transpose(0, 2, 1).reshape(-1, n_heldout)
    point, interval = compute_aggregate_stat_and_ci(mat, agg, return_interval_est=True)
    return float(point), float(interval[0]), float(interval[1])


def main():
    agg = GLOBAL_HELDOUT_CONFIG["global_heldout_settings"]["AGGREGATE_STAT"]

    # results[display_name][task_name] = (point, lo, hi) or None
    results = {}
    method_order = []
    for method_key, (mtype, display) in RESULTS_TO_PLOT.items():
        subpaths = [method_key] if isinstance(method_key, str) else list(method_key)
        method_order.append(display)
        results[display] = {}
        for task in TASK_LIST:
            metric = TASK_TO_METRIC_NAME[task]
            try:
                results[display][task] = unnormalized_overall_stat(
                    task, subpaths, mtype, metric, agg)
            except Exception as e:
                print(f"WARN: {display} / {task}: {e}")
                results[display][task] = None

    headers = ["Method"] + [TASK_TO_AXIS_DISPLAY_NAME[t] for t in TASK_LIST]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for display in method_order:
        row = [display]
        for task in TASK_LIST:
            v = results[display][task]
            if v is None:
                row.append("—")
            else:
                pt, lo, hi = v
                row.append(f"{pt:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines)

    metric_note = ", ".join(
        f"{TASK_TO_AXIS_DISPLAY_NAME[t]}={TASK_TO_METRIC_NAME[t]}" for t in TASK_LIST)
    header_note = (
        f"Unnormalized heldout returns. Aggregate stat = {agg}, "
        f"95% bootstrap CI shown as [lower, upper].\n"
        f"Per-task metric: {metric_note}.\n"
    )
    print("\n\n" + header_note)
    print(table)

    out = os.path.join(RESULTS_DIR, "figures", "unnormalized_returns_table.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(header_note + "\n" + table + "\n")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
