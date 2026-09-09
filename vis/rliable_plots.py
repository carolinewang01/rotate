"""rliable figures for the core result: aggregate interval estimates, a per-task
Median/IQM/Mean dashboard, and per-task probability of improvement.

Data convention (the subtle part). per_teammate_scores gives,
per (method, task), a (n_seeds, n_heldout_teammates) matrix of best-response-normalized
returns. rliable wants (n_runs, n_games) matrices, so:
  - aggregate figure: n_runs = seeds, n_games = n_tasks * n_heldout, i.e. each task's
    block concatenated along axis 1, so every (task, heldout teammate) pair is a "game".
  - per-task figures: that task's (n_seeds, n_heldout) matrix directly, so the "games"
    are the heldout evaluation teammates of that task.
n_runs may differ across methods; rliable bootstraps each algorithm separately, so no
truncation is done (mismatches are printed). n_games must match within a comparison.

Usage:
    python vis/rliable_plots.py
    python vis/rliable_plots.py --tasks lbf --reps 5000
"""
import argparse
import functools
import json
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from rliable import library as rly, metrics, plot_utils

from common.save_load_utils import load_train_run
from vis._rliable_jobs import poi_job, stat_job
import vis.compute_best_returns as cbr
from vis.plot_globals import (OUR_METHOD, OE_BASELINES, TEAMMATE_GEN_BASELINES,
                              TASK_TO_AXIS_DISPLAY_NAME, TASK_TO_METRIC_NAME,
                              RESULTS_DIR)
from vis.process_data import resolve_eval_dir

BOOTSTRAP_REPS = 25000  # matches common.stat_utils

DEFAULT_TASKS = [
    "lbf",
    "overcooked-v1/cramped_room",
    "overcooked-v1/asymm_advantages",
    "overcooked-v1/counter_circuit",
    "overcooked-v1/coord_ring",
    "overcooked-v1/forced_coord",
]


# Methods come from the same plot_globals dicts the figures use, so a batch added
# or repointed there cannot silently leave these plots comparing stale runs.
def _collect_methods():
    methods = {}
    for d in (OUR_METHOD, OE_BASELINES, TEAMMATE_GEN_BASELINES):
        for key, (kind, label) in d.items():
            paths = [key] if isinstance(key, str) else list(key)
            methods[label.lower()] = dict(paths=paths, kind=kind, label=label)
    return methods


METHODS = _collect_methods()

# get_heldout_agents restores orbax checkpoints; memoize so a multi-method x
# multi-task sweep pays that cost once per task rather than once per run.
cbr.get_heldout_agents = functools.lru_cache(maxsize=None)(cbr.get_heldout_agents)


def per_teammate_scores(task, spec, results_dir):
    """(n_seeds, n_heldout) best-response-normalized returns for one method."""
    with open(os.path.join(results_dir, task, "best_heldout_returns.json")) as f:
        best_returns = json.load(f)

    chunks = []
    for sub in spec["paths"]:
        try:
            eval_dir = resolve_eval_dir(results_dir, task, sub)
        except (FileNotFoundError, OSError):
            print(f"    [warn] no run with eval output for {sub} on {task}", file=sys.stderr)
            continue
        em = load_train_run(eval_dir)
        em = cbr.renormalize_eval_metrics(em, task, best_returns)
        arr = np.asarray(em[TASK_TO_METRIC_NAME[task]])
        if spec["kind"] == "open_ended":
            arr = arr[:, -1]                      # final open-ended iteration
        chunks.append(arr)                        # (seeds, heldout, episodes, agents)

    if not chunks:
        return None
    return np.concatenate(chunks, axis=0).mean(axis=(2, 3))           # (seeds, heldout)


DEFAULT_SAVE_DIR = os.path.join(RESULTS_DIR, "figures", "rliable")
OUR_LABEL = list(OUR_METHOD.values())[0][1]
# Same order (and tab10 sampling) as vis/bar_charts.py, so colors match the bar charts.
METHOD_ORDER = [label for d in (OUR_METHOD, OE_BASELINES, TEAMMATE_GEN_BASELINES)
                for (_, label) in d.values()]
METHOD_COLORS = {m: c for m, c in
                 zip(METHOD_ORDER, plt.cm.tab10(np.linspace(0, 1, int(len(METHOD_ORDER) * 1.5))))}


def save(fig, save_dir, name):
    os.makedirs(save_dir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(save_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight", dpi=200)
        paths.append(p)
    plt.close(fig)
    print(f"Saved {paths[0]} / {paths[1]}")
    return paths


def load_scores(tasks, results_dir):
    """method -> task -> (n_seeds, n_heldout)."""
    scores = {}
    for label in METHOD_ORDER:
        spec = METHODS[label.lower()]
        per_task = {}
        for task in tasks:
            arr = per_teammate_scores(task, spec, results_dir)
            if arr is None:
                print(f"[warn] no runs for {label} on {task}", file=sys.stderr)
                continue
            per_task[task] = arr
        if per_task:
            scores[label] = per_task
        else:
            print(f"[warn] dropping {label}: no runs on any task", file=sys.stderr)
    return scores


def aggregate_matrices(scores, tasks):
    """method -> (n_seeds, n_tasks * n_heldout), dropping methods missing a task."""
    out = {}
    for label, per_task in scores.items():
        if any(t not in per_task for t in tasks):
            missing = [t for t in tasks if t not in per_task]
            print(f"[warn] {label} missing {missing}; excluded from aggregate",
                  file=sys.stderr)
            continue
        n = min(a.shape[0] for a in per_task.values())
        if any(a.shape[0] != n for a in per_task.values()):
            counts = {t: int(per_task[t].shape[0]) for t in tasks}
            print(f"[warn] {label} has unequal seed counts across tasks {counts}; "
                  f"truncating to {n} for the aggregate matrix", file=sys.stderr)
        out[label] = np.concatenate([per_task[t][:n] for t in tasks], axis=1)
    return out


def plot_aggregate(agg, reps, save_dir):
    algorithms = [m for m in METHOD_ORDER if m in agg]
    fns = lambda x: np.array([metrics.aggregate_median(x), metrics.aggregate_iqm(x),
                              metrics.aggregate_mean(x), metrics.aggregate_optimality_gap(x)])
    pt, ci = rly.get_interval_estimates(agg, fns, reps=reps)
    fig, _ = plot_utils.plot_interval_estimates(
        pt, ci, metric_names=["Median", "IQM", "Mean", "Optimality Gap"],
        algorithms=algorithms[::-1],  # rliable draws index 0 at the bottom
        colors=METHOD_COLORS, xlabel="BR-Normalized Return",
        subfigure_width=3.6, row_height=0.45)
    save(fig, save_dir, "aggregate_interval_estimates")
    return pt, ci


# probability_of_improvement at 25k reps costs minutes per pair, so the per-task
# estimates are farmed out to a process pool (each job is a small array pair).
def run_jobs(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    # A spawned worker re-imports this module, hence vis.plot_globals, hence JAX;
    # pin the children to CPU so they do not each try to claim GPU memory. Set here,
    # after all data loading, so the parent's own JAX backend is untouched.
    os.environ["JAX_PLATFORMS"] = "cpu"
    # spawn, not fork: plot_globals imports JAX, and forking a multithreaded
    # JAX process can deadlock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, jobs))


def plot_prob_improvement(scores, tasks, reps, save_dir, workers):
    """All tasks on one row; the baseline names are drawn once, on the right."""
    baselines = [m for m in METHOD_ORDER if m != OUR_LABEL]
    jobs = []
    for task in tasks:
        for b in baselines:
            if task not in scores.get(OUR_LABEL, {}) or task not in scores.get(b, {}):
                print(f"[warn] skipping P({OUR_LABEL} > {b}) on {task}: missing runs",
                      file=sys.stderr)
                continue
            jobs.append(((task, b), scores[OUR_LABEL][task], scores[b][task], reps))
    print(f"bootstrapping {len(jobs)} probability-of-improvement pairs "
          f"on {workers} workers...")
    est = {(t, b): (p, lo, hi) for (t, b), p, lo, hi in run_jobs(poi_job, jobs, workers)}

    fig, axes = plt.subplots(1, len(tasks),
                             figsize=(2.9 * len(tasks), 0.45 * len(baselines) + 1.0))
    axes = np.atleast_1d(axes).ravel()
    results = {}
    for i, task in enumerate(tasks):
        ax = axes[i]
        keys = [b for b in baselines if (task, b) in est]
        if not keys:
            ax.axis("off")
            continue
        pt = {f"{OUR_LABEL},{b}": np.array([est[(task, b)][0]]) for b in keys}
        ci = {f"{OUR_LABEL},{b}": np.array([[est[(task, b)][1]], [est[(task, b)][2]]])
              for b in keys}
        results[task] = (pt, ci)
        before = set(fig.axes)
        plot_utils.plot_probability_of_improvement(
            pt, ci, ax=ax, xlabel="", left_ylabel="", right_ylabel="",
            xticks=[0.0, 0.5, 1.0], colors=[METHOD_COLORS[b] for b in keys])
        # plot_probability_of_improvement adds a twin axis carrying the baseline
        # (right-hand) tick labels; keep them on the last panel only.
        twin = (set(fig.axes) - before - {ax})
        ax.set_yticklabels([])       # left labels are all ROTATE
        if twin and i != len(tasks) - 1:
            twin.pop().set_yticklabels([])
        ax.axvline(0.5, color="k", linestyle="--", linewidth=1.2, alpha=0.7, zorder=0)
        ax.set_xlim(0.0, 1.0)
        ax.set_title(TASK_TO_AXIS_DISPLAY_NAME.get(task, task), fontsize="xx-large")
    fig.supxlabel(f"P({OUR_LABEL} > Baseline)", fontsize="xx-large")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, save_dir, "per_task_probability_of_improvement")
    return results


DASHBOARD_METRICS = ["Median", "IQM", "Mean"]


def plot_per_task_dashboard(scores, tasks, reps, save_dir, workers):
    """rliable interval-estimate dashboard per task: one row of Median/IQM/Mean
    panels per task, algorithm names on the left, task name on the right."""
    algorithms = [m for m in METHOD_ORDER if all(t in scores.get(m, {}) for t in tasks)]
    dropped = [m for m in METHOD_ORDER if m not in algorithms]
    if dropped:
        print(f"[warn] per-task dashboard drops {dropped} (missing tasks)", file=sys.stderr)
    jobs = [((m, task), scores[m][task], reps) for m in algorithms for task in tasks]
    print(f"bootstrapping {len(jobs)} per-task aggregate stats on {workers} workers...")
    est = {k: (np.asarray(pt), np.asarray(ci)) for k, pt, ci in run_jobs(stat_job, jobs, workers)}

    order = algorithms[::-1]  # index 0 at the bottom, as rliable draws it
    ncols = len(DASHBOARD_METRICS)
    fig, axes = plt.subplots(len(tasks), ncols,
                             figsize=(3.2 * ncols, (0.34 * len(order) + 0.40) * len(tasks)))
    axes = np.atleast_2d(axes)
    h = 0.6
    for r, task in enumerate(tasks):
        # One x-range per task row, so the three metrics are visually comparable.
        vals = [v for m in order for pt, ci in [est[(m, task)]]
                for v in list(pt) + list(ci.ravel())]
        pad = 0.04 * (max(vals) - min(vals))
        xlim = (max(0.0, min(vals) - pad), min(1.0, max(vals) + pad))
        for c in range(ncols):
            ax = axes[r, c]
            for k, m in enumerate(order):
                pt, ci = est[(m, task)]
                lo, hi = ci[0, c], ci[1, c]
                ax.barh(y=k, width=hi - lo, left=lo, height=h,
                        color=METHOD_COLORS[m], alpha=0.75, label=m)
                ax.vlines(x=pt[c], ymin=k - 7.5 * h / 16, ymax=k + 6 * h / 16,
                          color="k", alpha=0.5)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order if c == 0 else [], fontsize="large")
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(axis="x", labelsize="large")
            ax.tick_params(axis="y", length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.grid(True, axis="x", alpha=0.25)
            if r == 0:
                ax.set_title(DASHBOARD_METRICS[c], fontsize="xx-large")
            if c == ncols - 1:
                ax.set_ylabel(TASK_TO_AXIS_DISPLAY_NAME.get(task, task),
                              fontsize="x-large", rotation=270, labelpad=20)
                ax.yaxis.set_label_position("right")
    fig.supxlabel("BR-Normalized Return", fontsize="xx-large")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    save(fig, save_dir, "per_task_interval_estimates")
    return est


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--save_dir", default=DEFAULT_SAVE_DIR)
    ap.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    ap.add_argument("--workers", type=int, default=12,
                    help="processes for the per-task bootstraps (1 = serial)")
    ap.add_argument("--results_dir", default=RESULTS_DIR,
                    help="Results tree and source of the best_heldout_returns.json bounds. "
                         "Must be the canonical tree, else normalized returns are inflated.")
    args = ap.parse_args()

    print(f"# results + bounds: {args.results_dir}")
    print(f"# bootstrap reps: {args.reps}\n")
    scores = load_scores(args.tasks, args.results_dir)

    print("## per-(method, task) matrix shapes (n_seeds, n_heldout)")
    for m in METHOD_ORDER:
        shapes = {TASK_TO_AXIS_DISPLAY_NAME.get(t, t): tuple(scores[m][t].shape)
                  for t in args.tasks if t in scores.get(m, {})}
        print(f"- {m}: {shapes}")
    seed_counts = {m: sorted({int(a.shape[0]) for a in scores[m].values()}) for m in scores}
    if len({tuple(v) for v in seed_counts.values()}) > 1:
        print(f"\n[note] seed counts differ across methods: {seed_counts}. "
              "No truncation is applied; rliable bootstraps each method separately.")

    agg = aggregate_matrices(scores, args.tasks)
    print("\n## aggregate matrices (n_runs, n_games)")
    for m, a in agg.items():
        print(f"- {m}: {a.shape}")

    pt, ci = plot_aggregate(agg, args.reps, args.save_dir)
    print("\n## Aggregate estimates [95% CI]\n")
    print("| Method | Median | IQM | Mean | Optimality Gap |")
    print("|---|---|---|---|---|")
    for m in [x for x in METHOD_ORDER if x in pt]:
        cells = " | ".join(f"{pt[m][i]:.3f} [{ci[m][0, i]:.3f}, {ci[m][1, i]:.3f}]"
                           for i in range(4))
        print(f"| {m} | {cells} |")

    poi = plot_prob_improvement(scores, args.tasks, args.reps, args.save_dir, args.workers)
    print(f"\n## P({OUR_LABEL} > baseline) per task [95% CI]\n")
    print("| Task | Baseline | P | 95% CI |")
    print("|---|---|---|---|")
    for task, (p, c) in poi.items():
        for k in p:
            print(f"| {TASK_TO_AXIS_DISPLAY_NAME.get(task, task)} | {k.split(',')[1]} "
                  f"| {float(p[k][0]):.3f} | [{c[k][0, 0]:.3f}, {c[k][1, 0]:.3f}] |")

    est = plot_per_task_dashboard(scores, args.tasks, args.reps, args.save_dir, args.workers)
    for ci_, name in enumerate(DASHBOARD_METRICS):
        print(f"\n## Per-task {name} [95% CI]\n")
        print("| Method | " + " | ".join(TASK_TO_AXIS_DISPLAY_NAME.get(t, t)
                                         for t in args.tasks) + " |")
        print("|" + "---|" * (len(args.tasks) + 1))
        for m in METHOD_ORDER:
            if (m, args.tasks[0]) not in est:
                continue
            cells = " | ".join(
                f"{est[(m, t)][0][ci_]:.3f} [{est[(m, t)][1][0, ci_]:.3f}, "
                f"{est[(m, t)][1][1, ci_]:.3f}]" for t in args.tasks)
            print(f"| {m} | {cells} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
