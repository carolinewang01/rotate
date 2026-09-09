'''Compare methods on a single task (partially observable or N-agent), as a markdown/latex table.

Complements vis/tables.py: that compares one metric across MANY tasks; this compares MANY
methods on ONE task, with a column per heldout agent plus an overall column.

Run dirs come from PARTIAL_OBS_PATHS / NAGENT_PATHS in vis/plot_globals.py. Those are FULL
run dirs, so this script does its own loading rather than reusing load_results_for_task.

Usage:
    python vis/single_task_table.py
    python vis/single_task_table.py --task lbf-fov-2 --metric returned_episode_returns
    python vis/single_task_table.py --task lbf_2ego_2tm
    python vis/single_task_table.py --formats md latex csv --save-dir results/vis
    python vis/single_task_table.py --methods "ROTATE (recurrent)" "CoMeDi (recurrent)"
'''
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from common.plot_utils import get_metric_names
from common.save_load_utils import load_train_run
from vis.plot_globals import (
    CACHE_FILENAME,
    GLOBAL_HELDOUT_CONFIG,
    NAGENT_PATHS,
    PARTIAL_OBS_PATHS,
    TASK_TO_ENV_NAME,
    TASK_TO_METRIC_NAME,
    TASK_TO_PLOT_TITLE,
)
from vis.process_data import heldout_metrics_per_agent

TASK_TO_METHOD_PATHS = {**PARTIAL_OBS_PATHS, **NAGENT_PATHS}


def heldout_agent_names(task_name):
    '''Heldout agent names. heldout_eval iterates heldout_set in config order, so the
    yaml key order IS the column order of the saved metrics.'''
    return list(GLOBAL_HELDOUT_CONFIG["heldout_set"][task_name].keys())


def prettify_agent_name(name):
    '''seq_agent_lexi -> lexi. Keeps the table narrow enough to read.'''
    return name[len("seq_agent_"):] if name.startswith("seq_agent_") else name


def load_method_results(task_name, method_paths, load_from_cache=True):
    '''Summarise heldout eval metrics per method.

    Args:
        method_paths: {display_name: (method_type, run_dir)}
    Returns:
        ({display_name: summary_data}, [(display_name, reason) for methods that failed])
    '''
    env_name = TASK_TO_ENV_NAME[task_name]
    results, skipped = {}, []

    for display_name, (method_type, run_dir) in method_paths.items():
        eval_dir = os.path.join(run_dir, "heldout_eval_metrics")
        if not os.path.isdir(eval_dir):
            # Usually means the run had local_logger.save_eval_out=false.
            skipped.append((display_name, f"no heldout_eval_metrics/ under {run_dir}"))
            continue

        cache_path = os.path.join(eval_dir, CACHE_FILENAME)
        summary_data = None
        if load_from_cache and os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    summary_data = pickle.load(f)
                print(f"[cache] {display_name} <- {cache_path}")
            except Exception as e:
                print(f"[cache] failed for {display_name} ({e}); recomputing")

        if summary_data is None:
            try:
                eval_metrics = load_train_run(eval_dir)
                # Only summarise metrics actually on disk -- older runs may predate one.
                metric_names = tuple(m for m in get_metric_names(env_name) if m in eval_metrics)
                if not metric_names:
                    skipped.append((display_name, f"none of {get_metric_names(env_name)} in metrics"))
                    continue
                # A leading iteration axis (5 dims) must be indexed even for teammate
                # generation methods: the N-agent CoMeDi run saves a singleton one.
                has_iter_axis = (method_type == "open_ended"
                                 or np.asarray(eval_metrics[metric_names[0]]).ndim == 5)
                summary_data = heldout_metrics_per_agent(
                    GLOBAL_HELDOUT_CONFIG, eval_metrics, metric_names,
                    oel_method=has_iter_axis,
                )
                with open(cache_path, "wb") as f:
                    pickle.dump(summary_data, f)
                print(f"[computed] {display_name} -> cached at {cache_path}")
            except Exception as e:
                skipped.append((display_name, repr(e)))
                continue

        results[display_name] = summary_data

    return results, skipped


def build_dataframe(results, task_name, metric_name, aggregate_stat, show_ci=True):
    '''Rows = methods, columns = Overall + one per heldout agent.'''
    agent_names = heldout_agent_names(task_name)
    stat_key = f"overall_{aggregate_stat}"
    per_agent_key = f"{aggregate_stat}_per_agent"

    def fmt(point, lo, hi):
        return f"{point:.3f} ({lo:.3f}, {hi:.3f})" if show_ci else f"{point:.3f}"

    rows = {}
    for display_name, summary in results.items():
        if metric_name not in summary:
            print(f"WARNING: metric '{metric_name}' missing for {display_name}; skipping row. "
                  f"Available: {sorted(summary.keys())}")
            continue
        m = summary[metric_name]
        row = {"Overall": fmt(m[stat_key], m["overall_lower_ci"], m["overall_upper_ci"])}

        per_agent = np.asarray(m[per_agent_key])
        lo, hi = np.asarray(m["per_agent_lower_ci"]), np.asarray(m["per_agent_upper_ci"])
        if len(per_agent) != len(agent_names):
            # Zipping mismatched lists would silently mislabel every column.
            raise ValueError(
                f"{display_name}: {len(per_agent)} heldout agents in metrics but "
                f"{len(agent_names)} in global_heldout_settings for '{task_name}'. "
                "The eval was run against a different heldout set than is configured."
            )
        for i, agent in enumerate(agent_names):
            row[prettify_agent_name(agent)] = fmt(per_agent[i], lo[i], hi[i])
        rows[display_name] = row

    return pd.DataFrame.from_dict(rows, orient="index")


def to_latex(df, task_name, metric_name, aggregate_stat):
    '''booktabs table. Escapes underscores so the output compiles as-is.'''
    def esc(s):
        return str(s).replace("_", r"\_")

    col_fmt = "l" + "c" * len(df.columns)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{esc(TASK_TO_PLOT_TITLE.get(task_name, task_name))}: "
        rf"{esc(metric_name)} ({esc(aggregate_stat)} with 95\% CI) against each heldout agent.}}",
        rf"\label{{tab:{task_name.replace('/', '-')}-{metric_name.replace('_', '-')}}}",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(["Method"] + [esc(c) for c in df.columns]) + r" \\",
        r"\midrule",
    ]
    for method, row in df.iterrows():
        lines.append(" & ".join([esc(method)] + [esc(v) for v in row.tolist()]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="lbf-fov-2",
                        help="task name; must be a key of PARTIAL_OBS_PATHS or NAGENT_PATHS "
                             "(default: lbf-fov-2)")
    parser.add_argument("--metric", default=None,
                        help="metric to tabulate (default: TASK_TO_METRIC_NAME[task])")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="subset of the task's display names, in output order")
    parser.add_argument("--formats", nargs="+", default=["md", "latex"],
                        choices=["md", "latex", "csv"], help="output formats to write")
    parser.add_argument("--save-dir", default=None,
                        help="directory to write files into; if omitted, only prints")
    parser.add_argument("--savename", default=None,
                        help="basename for output files (default: <task>_comparison)")
    parser.add_argument("--no-cache", action="store_true",
                        help="recompute summary stats instead of reading cached pickles")
    parser.add_argument("--no-ci", action="store_true", help="print point estimates only")
    args = parser.parse_args()

    if args.task not in TASK_TO_METHOD_PATHS:
        raise SystemExit(f"No PARTIAL_OBS_PATHS/NAGENT_PATHS entry for '{args.task}'. "
                         f"Available: {sorted(TASK_TO_METHOD_PATHS)}")

    method_paths = dict(TASK_TO_METHOD_PATHS[args.task])
    if args.methods:
        missing = [m for m in args.methods if m not in method_paths]
        if missing:
            raise SystemExit(f"Unknown method(s) {missing}. "
                             f"Available: {sorted(method_paths)}")
        method_paths = {m: method_paths[m] for m in args.methods}

    metric_name = args.metric or TASK_TO_METRIC_NAME[args.task]
    aggregate_stat = GLOBAL_HELDOUT_CONFIG["global_heldout_settings"]["AGGREGATE_STAT"]

    results, skipped = load_method_results(
        args.task, method_paths, load_from_cache=not args.no_cache)

    if skipped:
        print("\nWARNING: could not load the following methods:")
        for name, reason in skipped:
            print(f"  - {name}: {reason}")

    if not results:
        raise SystemExit("\nNo methods loaded; nothing to tabulate.")

    df = build_dataframe(results, args.task, metric_name, aggregate_stat,
                         show_ci=not args.no_ci)

    title = TASK_TO_PLOT_TITLE.get(args.task, args.task)
    print(f"\n{title} -- {metric_name} ({aggregate_stat}"
          f"{'' if args.no_ci else ', 95% CI'})")
    print("=" * 100)
    print(df.to_string())
    print("=" * 100)

    md = df.to_markdown()
    tex = to_latex(df, args.task, metric_name, aggregate_stat)
    if "md" in args.formats:
        print("\n--- markdown ---\n" + md)
    if "latex" in args.formats:
        print("\n--- latex ---\n" + tex)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        savename = args.savename or f"{args.task.replace('/', '_')}_comparison"
        written = []
        if "md" in args.formats:
            path = os.path.join(args.save_dir, f"{savename}.md")
            with open(path, "w") as f:
                f.write(f"# {title}\n\n_{metric_name} ({aggregate_stat}"
                        f"{'' if args.no_ci else ', 95% CI'})_\n\n{md}\n")
            written.append(path)
        if "latex" in args.formats:
            path = os.path.join(args.save_dir, f"{savename}.tex")
            with open(path, "w") as f:
                f.write(tex + "\n")
            written.append(path)
        if "csv" in args.formats:
            path = os.path.join(args.save_dir, f"{savename}.csv")
            df.to_csv(path)
            written.append(path)
        for path in written:
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
