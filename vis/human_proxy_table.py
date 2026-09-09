"""Aggregate per-layout human proxy eval outputs into one methods x layouts table.

evaluation/run.py --config-name human_proxy_eval writes one markdown table per layout
under results/<task>/human_proxy_eval/<timestamp>/. This collects the most recent run
for each layout into a single table (markdown + LaTeX) for the paper.

Usage:
  python vis/human_proxy_table.py --save_dir results/tables
"""
import argparse
import os
import re

import pandas as pd

from vis.plot_globals import TASK_TO_AXIS_DISPLAY_NAME, RESULTS_DIR

LAYOUTS = ["overcooked-v1/cramped_room", "overcooked-v1/asymm_advantages",
           "overcooked-v1/counter_circuit", "overcooked-v1/coord_ring",
           "overcooked-v1/forced_coord"]

METHOD_DISPLAY_NAME = {
    "rotate": "ROTATE",
    "comedi": "CoMeDi",
    "open_ended_minimax": "Minimax Return",
    "paired": "PAIRED",
    "fcp": "FCP",
    "brdiv": "BRDiv",
    "cole": "COLE",
}

CELL_RE = re.compile(r"^\|\s*([\w\-]+)\s*\|\s*([\d.]+)\s*\(([\d.]+),\s*([\d.]+)\)\s*\|")


def find_latest_run(results_dir, task):
    """Most recent human_proxy_eval run for a task that actually produced a table."""
    base = os.path.join(results_dir, task, "human_proxy_eval")
    if not os.path.isdir(base):
        return None
    candidates = []
    for d in os.listdir(base):
        run = os.path.join(base, d)
        if os.path.isdir(run) and any(f.endswith("normalized=True.md") for f in os.listdir(run)):
            candidates.append(run)
    return max(candidates, key=os.path.getmtime) if candidates else None


def parse_run(run_dir, metric):
    path = os.path.join(run_dir, f"{metric}_mean_normalized=True.md")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            m = CELL_RE.match(line.strip())
            if m:
                name, val, lo, hi = m.group(1), *map(float, m.groups()[1:])
                out[name] = (val, lo, hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=RESULTS_DIR)
    ap.add_argument("--metric", default="base_return")
    ap.add_argument("--save_dir", default=f"{RESULTS_DIR}/tables")
    ap.add_argument("--savename", default="human_proxy_all_baselines")
    args = ap.parse_args()

    per_layout = {}
    for task in LAYOUTS:
        run = find_latest_run(args.results_dir, task)
        if run is None:
            print(f"WARNING: no human_proxy_eval run found for {task}")
            continue
        print(f"{task}: {run}")
        per_layout[task] = parse_run(run, args.metric)

    methods = [m for m in METHOD_DISPLAY_NAME if any(m in v for v in per_layout.values())]
    missing = [m for m in METHOD_DISPLAY_NAME if m not in methods]
    if missing:
        print(f"NOTE: absent from all layouts (not evaluated): {', '.join(missing)}")

    rows = {}
    for task, cells in per_layout.items():
        col = TASK_TO_AXIS_DISPLAY_NAME[task]
        rows[col] = [
            f"{cells[m][0]:.2f} ({cells[m][1]:.2f}, {cells[m][2]:.2f})" if m in cells else "--"
            for m in methods
        ]
    df = pd.DataFrame(rows, index=[METHOD_DISPLAY_NAME[m] for m in methods])

    print("\n" + df.to_string())

    os.makedirs(args.save_dir, exist_ok=True)
    df.to_csv(os.path.join(args.save_dir, f"{args.savename}.csv"))
    with open(os.path.join(args.save_dir, f"{args.savename}.md"), "w") as f:
        f.write(df.to_markdown() + "\n")

    latex = df.copy()
    for col in latex.columns:
        vals = {i: float(c.split(" ")[0]) for i, c in latex[col].items() if c != "--"}
        if vals:
            best = max(vals, key=vals.get)
            latex.loc[best, col] = r"\textbf{" + latex.loc[best, col] + "}"
    with open(os.path.join(args.save_dir, f"{args.savename}.tex"), "w") as f:
        f.write(latex.to_latex(escape=False, column_format="l" + "c" * len(latex.columns)))
    print(f"\nSaved to {args.save_dir}/{args.savename}.{{csv,md,tex}}")


if __name__ == "__main__":
    main()
