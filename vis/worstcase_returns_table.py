"""Compare methods by WORST-CASE normalized heldout return.

For each method and task, reports the minimum over heldout teammates of the
per-teammate normalized aggregate stat -- i.e. the heldout teammate against which
the method performs worst -- together with that estimate's 95% bootstrap CI. This
is a robustness view: higher worst-case = the method never collapses against a
particular teammate.

Uses the same best-returns-normalized pipeline as the `core` bar chart
(bar_charts.py, plot_type=core): metrics are unnormalized with per-agent bounds
and renormalized by best-observed returns, then heldout_metrics_per_agent gives
per-teammate aggregate stats + CIs. Values are directly comparable to the
normalized core plot (roughly in [0, 1]).

Usage:
    python -m vis.worstcase_returns_table
"""
import os
import pickle

import numpy as np

from common.plot_utils import get_metric_names
from common.save_load_utils import load_train_run
from vis.compute_best_returns import load_best_returns, renormalize_eval_metrics
from vis.process_data import (heldout_metrics_per_agent, resolve_eval_dir,
                              concat_eval_metrics_along_seeds)
from vis.plot_globals import (
    OE_BASELINES, TEAMMATE_GEN_BASELINES, OUR_METHOD,
    GLOBAL_HELDOUT_CONFIG, TASK_TO_METRIC_NAME, TASK_TO_ENV_NAME,
    TASK_TO_AXIS_DISPLAY_NAME, RESULTS_DIR, CACHE_FILENAME,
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

# Cache written by load_results_for_task when renormalize_metrics=True.
RENORM_CACHE = CACHE_FILENAME.replace(".pkl", "_renormalized.pkl")


def _normalized_summary(task_name, method_subpaths, method_type):
    """Best-returns-normalized per-teammate summary for one (task, method).

    Matches load_results_for_task(renormalize_metrics=True) -- same run selection,
    same seed-axis merge across batches, same renormalization and the same
    heldout_metrics_per_agent call -- and reads/writes the renormalized summary cache.
    method_subpaths holds one run subpath per seed batch; several are concatenated
    along the seed axis (e.g. two 3-seed runs -> 6 seeds).
    """
    eval_dirs = [resolve_eval_dir(RESULTS_DIR, task_name, sp) for sp in method_subpaths]
    cache = os.path.join(eval_dirs[0], RENORM_CACHE)
    if len(eval_dirs) > 1:
        cache = cache.replace(".pkl", f"_merged{len(eval_dirs)}runs.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)

    env_name = TASK_TO_ENV_NAME[task_name]
    per_run = [load_train_run(d) for d in eval_dirs]
    eval_metrics = per_run[0] if len(per_run) == 1 else concat_eval_metrics_along_seeds(per_run)
    best_returns = load_best_returns(task_name)
    eval_metrics = renormalize_eval_metrics(eval_metrics, task_name, best_returns)
    summary = heldout_metrics_per_agent(
        GLOBAL_HELDOUT_CONFIG, eval_metrics, get_metric_names(env_name),
        oel_method=(method_type == "open_ended"),
    )
    with open(cache, "wb") as f:
        pickle.dump(summary, f)
    return summary


def _worst_case(summary, metric, agg):
    """Worst (minimum) per-teammate point estimate and its 95% CI for a metric."""
    d = summary[metric]
    per_agent = np.asarray(d[f"{agg}_per_agent"], dtype=float)
    lower = np.asarray(d["per_agent_lower_ci"], dtype=float)
    upper = np.asarray(d["per_agent_upper_ci"], dtype=float)
    idx = int(np.argmin(per_agent))
    return float(per_agent[idx]), float(lower[idx]), float(upper[idx]), idx


def main():
    agg = GLOBAL_HELDOUT_CONFIG["global_heldout_settings"]["AGGREGATE_STAT"]

    # results[display_name][task_name] = (point, lo, hi, worst_teammate_idx) or None
    results = {}
    method_order = []
    for method_key, (mtype, display) in RESULTS_TO_PLOT.items():
        subpaths = [method_key] if isinstance(method_key, str) else list(method_key)
        method_order.append(display)
        results[display] = {}
        for task in TASK_LIST:
            metric = TASK_TO_METRIC_NAME[task]
            try:
                summary = _normalized_summary(task, subpaths, mtype)
                results[display][task] = _worst_case(summary, metric, agg)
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
                pt, lo, hi, _ = v
                row.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines)

    header_note = (
        f"Worst-case normalized heldout return: min over heldout teammates of the "
        f"per-teammate {agg} (best-returns normalized, ~[0, 1]). "
        f"95% bootstrap CI shown as [lower, upper].\n"
    )
    print("\n\n" + header_note)
    print(table)

    out = os.path.join(RESULTS_DIR, "figures", "worstcase_returns_table.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(header_note + "\n" + table + "\n")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
