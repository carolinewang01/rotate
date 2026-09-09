"""Appendix table: per-teammate normalization upper bounds.

Reads each task's results/<task>/best_heldout_returns.json (the metric named in
vis/plot_globals.TASK_TO_METRIC_NAME) and writes a LaTeX table of the
per-teammate upper bounds used for min-max normalization of evaluation returns.
Teammate display names match the XP-matrix tick labels (yaml order expanded over
idx_list, as in vis/heldout_xp_tables.py).
"""
import json
import os
import sys

import omegaconf

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
from vis.plot_globals import TASK_TO_METRIC_NAME, RESULTS_DIR  # noqa: E402
from vis.heldout_xp_tables import teammate_display_names, _HELDOUT_YAML  # noqa: E402

OUT_PATH = os.path.join(_PROJECT_ROOT, "results/tables/normalization_bounds.tex")

# task key in the heldout yaml -> pretty title (results dir == task key)
TASKS = [
    ("lbf", "LBF"),
    ("overcooked-v1/cramped_room", "Cramped Room"),
    ("overcooked-v1/asymm_advantages", "Asymm. Advantages"),
    ("overcooked-v1/counter_circuit", "Counter Circuit"),
    ("overcooked-v1/coord_ring", "Coord. Ring"),
    ("overcooked-v1/forced_coord", "Forced Coord."),
]

CAPTION = (
    "Per-teammate upper bounds used for min-max normalization of evaluation "
    "returns (the lower bound is always 0). Each bound is obtained from the "
    "RL-trained best-response return estimate, revised upward whenever any "
    "evaluated policy exceeded it. Units are percent of food eaten for LBF and "
    "the unshaped base return for the Overcooked tasks."
)


def _fmt(v, metric):
    if v is None:
        return "--"
    if metric in ("percent_eaten", "base_return") and v > 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _tex_escape(s):
    return s.replace("_", "\\_")


def load_task(task_key):
    cfg = omegaconf.OmegaConf.load(_HELDOUT_YAML)
    names = teammate_display_names(cfg["heldout_set"][task_key])
    metric = TASK_TO_METRIC_NAME[task_key]
    json_path = os.path.join(RESULTS_DIR, task_key, "best_heldout_returns.json")
    bounds = json.load(open(json_path))[metric]
    if len(bounds) != len(names):
        raise ValueError(f"{task_key}: {len(bounds)} bounds vs {len(names)} teammates")
    return names, [_fmt(b, metric) for b in bounds]


def block(title, names, vals):
    lines = ["\\begin{tabular}[t]{lr}", "\\toprule",
             f"\\multicolumn{{2}}{{c}}{{\\textbf{{{title}}}}} \\\\",
             "Teammate & Bound \\\\", "\\midrule"]
    for n, v in zip(names, vals):
        lines.append(f"{_tex_escape(n)} & {v} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    blocks = [block(title, *load_task(key)) for key, title in TASKS]
    body = ["\\begin{table}[htbp]", "\\centering", "\\small",
            blocks[0], "\\hfill", blocks[1], "\\hfill", blocks[2],
            "\\\\[1.5em]",
            blocks[3], "\\hfill", blocks[4], "\\hfill", blocks[5],
            f"\\caption{{{CAPTION}}}",
            "\\label{tab:normalization_bounds}",
            "\\end{table}", ""]
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write("\n".join(body))
    print(f"Wrote {OUT_PATH}")
