"""Cross-play (XP) tables for the held-out evaluation set.

Rows are the held-out teammates (evaluation/configs/global_heldout_settings.yaml);
column j is the best response trained for teammate j
(evaluation/configs/global_heldout_xp_br.yaml, aligned index-for-index), so cell
[i, i] is each teammate paired with its own BR. Normalization divides each column
by its maximum over the held-out set.

Per-episode results are cached under --cache_dir. Without a cache, or with
--recompute-cache, this reruns the evaluation (`evaluation/run.py -cn
heldout_xp_eval_set`), which requires the BR
checkpoints:

  python scripts/download_heldout_br.py --task lbf
  python vis/heldout_xp_tables.py --tasks lbf --recompute-cache
  python scripts/download_heldout_br.py --task lbf --cleanup

Outputs per task: `<task>_xp_{raw,normalized}.csv`, matching `.pdf` heatmaps, and
`<task>_xp_tidy.csv` (long-form, 95% CIs). Across tasks: `heldout_xp_tables.md`
(raw + normalized) and `heldout_xp_diag_offdiag.md`.

  python vis/heldout_xp_tables.py    # rebuild all tables from the cache
"""
import argparse
import csv
import glob
import os
import subprocess
import sys

import numpy as np
import omegaconf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
from common.stat_utils import compute_aggregate_stat_and_ci_per_task  # noqa: E402

_HELDOUT_YAML = os.path.join(_PROJECT_ROOT, "evaluation/configs/global_heldout_settings.yaml")
_XP_CONFIG = "heldout_xp_eval_set"
_RUN_LABEL = "heldout_xp_tables"
_AGG_STAT = "mean"

# task key (as in the heldout/BR yamls) -> (metric to tabulate, pretty title).
# The task key doubles as the hydra `task=` override.
TASKS = {
    "lbf": ("returned_episode_returns", "LBF"),
    "overcooked-v1/cramped_room": ("base_return", "Cramped Room"),
    "overcooked-v1/asymm_advantages": ("base_return", "Asymm. Advantages"),
    "overcooked-v1/counter_circuit": ("base_return", "Counter Circuit"),
    "overcooked-v1/coord_ring": ("base_return", "Coord. Ring"),
    "overcooked-v1/forced_coord": ("base_return", "Forced Coord."),
}


def _safe(task_key):
    return task_key.replace("/", "_")


def teammate_display_names(heldout_task_cfg):
    """Display names for one task's held-out teammates, in yaml order, expanded
    over each entry's idx_list -- e.g. `brdiv-conf1` with idx_list [0, 1, 2]
    becomes `brdiv-conf1 (0)`, `(1)`, `(2)`. This is the row order the evaluation
    produces, and (by construction of global_heldout_xp_br.yaml) the column order
    of the matching BRs."""
    out = []
    for name, cfg in heldout_task_cfg.items():
        idx_list = cfg.get("idx_list", None)
        if idx_list is None:
            out.append(name)
            continue
        for e in idx_list:
            if isinstance(e, str) or not hasattr(e, "__iter__"):
                out.append(f"{name} ({e})")
            else:
                out.append(f"{name} ({', '.join(str(x) for x in e)})")
    return out


def run_xp_eval(task_key):
    """Run the XP evaluation for one task and return the path to the raw .npz
    it writes into its hydra output dir."""
    cmd = [sys.executable, "evaluation/run.py", "-cn", _XP_CONFIG,
           f"task={task_key}", f"label={_RUN_LABEL}"]
    print(f"Running XP evaluation for {task_key}:\n  {' '.join(cmd)}")
    env = dict(os.environ, PYTHONPATH=_PROJECT_ROOT)
    subprocess.run(cmd, cwd=_PROJECT_ROOT, env=env, check=True)

    pattern = os.path.join(
        _PROJECT_ROOT, "results", task_key, "heldout_xp_matrix", _RUN_LABEL,
        "*", "xp_matrix_raw.npz")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not matches:
        raise RuntimeError(f"Evaluation produced no xp_matrix_raw.npz under {pattern}")
    return matches[-1]


def load_or_compute(task_key, cache_dir, metric_name, recompute):
    """Return (per_episode_data, row_names, col_names) for one task, where
    per_episode_data has shape (num_teammates, num_brs, num_eval_episodes).

    Reads the cache if present, otherwise runs the evaluation and writes it."""
    cache_path = os.path.join(cache_dir, f"{_safe(task_key)}_xp.npz")
    if os.path.exists(cache_path) and not recompute:
        print(f"{task_key}: using cache {os.path.relpath(cache_path, _PROJECT_ROOT)}")
    else:
        why = "--recompute-cache" if os.path.exists(cache_path) else "no cache"
        print(f"{task_key}: {why}; running the evaluation.")
        raw_npz = run_xp_eval(task_key)
        raw = np.load(raw_npz, allow_pickle=True)
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(
            cache_path,
            data=raw[metric_name],
            row_names=raw["row_names"],
            col_names=raw["col_names"],
            metric_name=np.array(metric_name),
        )
        print(f"Wrote cache to {os.path.relpath(cache_path, _PROJECT_ROOT)}")

    cached = np.load(cache_path, allow_pickle=True)
    data = np.asarray(cached["data"], dtype=float)
    row_names = [str(x) for x in cached["row_names"]]
    col_names = [str(x) for x in cached["col_names"]]
    if data.shape[0] != data.shape[1]:
        raise ValueError(
            f"{task_key}: XP matrix is not square ({data.shape[:2]}); the BR set in "
            "global_heldout_xp_br.yaml must align index-for-index with the heldout set.")
    return data, row_names, col_names


def means_and_cis(data):
    """Per-cell mean and bootstrapped 95% CI over episodes, using the same
    estimator as the rest of the codebase (rliable, 25k reps).

    data: (R, C, num_eval_episodes). Returns three (R, C) arrays."""
    n_rows, n_cols, _ = data.shape
    mean = np.zeros((n_rows, n_cols))
    lo = np.zeros((n_rows, n_cols))
    hi = np.zeros((n_rows, n_cols))
    for i in range(n_rows):
        # (num_eval_episodes, num_cols): one "task" per column, as the helper expects.
        point, interval = compute_aggregate_stat_and_ci_per_task(
            data[i].transpose(1, 0), _AGG_STAT, return_interval_est=True)
        mean[i] = point
        lo[i] = interval[:, 0]
        hi[i] = interval[:, 1]
    return mean, lo, hi


def normalize_by_column_max(mat):
    """Divide each column by its maximum over the held-out set."""
    col_max = np.nanmax(mat, axis=0, keepdims=True)
    col_max = np.where(np.abs(col_max) < 1e-12, np.nan, col_max)
    return mat / col_max


def write_matrix_csv(path, mat, row_labels, col_labels):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["teammate \\ BR"] + col_labels)
        for i, lab in enumerate(row_labels):
            w.writerow([lab] + [f"{mat[i, j]:.4f}" for j in range(mat.shape[1])])


def write_tidy_csv(path, row_labels, col_labels, raw, raw_lo, raw_hi, norm):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_teammate", "col_br",
                    "raw_mean", "raw_ci_low", "raw_ci_high", "norm_mean"])
        for i, r in enumerate(row_labels):
            for j, c in enumerate(col_labels):
                w.writerow([r, c, f"{raw[i, j]:.4f}", f"{raw_lo[i, j]:.4f}",
                            f"{raw_hi[i, j]:.4f}", f"{norm[i, j]:.4f}"])


def markdown_table(mat, row_labels, col_labels, fmt):
    lines = ["| teammate \\ BR | " + " | ".join(col_labels) + " |",
             "|" + "---|" * (len(col_labels) + 1)]
    for i, lab in enumerate(row_labels):
        cells = [format(mat[i, j], fmt) if np.isfinite(mat[i, j]) else ""
                 for j in range(mat.shape[1])]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def draw_heatmap(mat, row_labels, col_labels, title, out_path, cmap, vmin, vmax,
                 cbar_label, annot_fmt):
    n_rows, n_cols = mat.shape
    fig, ax = plt.subplots(figsize=(max(6, n_cols * 0.6), max(5, n_rows * 0.6)))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xlabel("Best Response")
    ax.set_ylabel("Heldout teammate")
    ax.set_title(title, fontsize=13)
    # cell text color chosen by luminance
    finite = mat[np.isfinite(mat)]
    lo = float(np.min(finite)) if finite.size else 0.0
    hi = float(np.max(finite)) if finite.size else 1.0
    span = (hi - lo) or 1.0
    for i in range(n_rows):
        for j in range(n_cols):
            v = mat[i, j]
            if not np.isfinite(v):
                continue
            shade = (v - lo) / span
            color = "white" if shade < 0.5 else "black"
            ax.text(j, i, format(v, annot_fmt), ha="center", va="center",
                    fontsize=6, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _offdiag_stats(mat):
    n = mat.shape[0]
    diag = np.array([mat[i, i] for i in range(n)])
    off = mat[~np.eye(n, dtype=bool)]
    return float(np.nanmean(diag)), float(np.nanmean(off))


def process_task(task_key, cache_dir, out_dir, heldout, recompute):
    metric_name, title = TASKS[task_key]
    data, row_names, col_names = load_or_compute(
        task_key, cache_dir, metric_name, recompute)

    # Prefer the yaml-derived display names for rows; they carry the idx_list
    # index (e.g. `brdiv-conf1 (0)`) that the evaluation's row names elide.
    displays = teammate_display_names(heldout[task_key])
    if len(displays) != data.shape[0]:
        print(f"WARN: {task_key}: {len(displays)} yaml teammates vs "
              f"{data.shape[0]} evaluated rows; using the evaluated names.")
        displays = row_names

    raw, raw_lo, raw_hi = means_and_cis(data)
    norm = normalize_by_column_max(raw)

    os.makedirs(out_dir, exist_ok=True)
    safe = _safe(task_key)
    write_matrix_csv(os.path.join(out_dir, f"{safe}_xp_raw.csv"), raw, displays, col_names)
    write_matrix_csv(os.path.join(out_dir, f"{safe}_xp_normalized.csv"), norm, displays, col_names)
    write_tidy_csv(os.path.join(out_dir, f"{safe}_xp_tidy.csv"),
                   displays, col_names, raw, raw_lo, raw_hi, norm)

    draw_heatmap(
        raw, displays, col_names, title,
        os.path.join(out_dir, f"{safe}_xp_raw.pdf"),
        cmap="viridis", vmin=None, vmax=None, cbar_label="Return", annot_fmt=".2f")
    draw_heatmap(
        norm, displays, col_names, title,
        os.path.join(out_dir, f"{safe}_xp_normalized.pdf"),
        cmap="magma", vmin=0.0, vmax=1.0, cbar_label="Normalized Return", annot_fmt=".2f")

    d_raw, o_raw = _offdiag_stats(raw)
    d_norm, o_norm = _offdiag_stats(norm)
    print(f"{task_key}: {raw.shape[0]}x{raw.shape[1]} | "
          f"raw diag={d_raw:.2f} offdiag={o_raw:.2f} | "
          f"norm diag={d_norm:.3f} offdiag={o_norm:.3f}")
    return {"task_key": task_key, "title": title, "metric": metric_name,
            "n": raw.shape[0], "displays": displays, "col_names": col_names,
            "raw": raw, "norm": norm,
            "raw_diag": d_raw, "raw_offdiag": o_raw,
            "norm_diag": d_norm, "norm_offdiag": o_norm}


def write_markdown_tables(path, stats):
    """One raw and one normalized markdown table per task."""
    lines = [
        "# Held-out evaluation set: cross-play (XP) matrices",
        "",
        "Rows are the held-out evaluation teammates "
        "(`evaluation/configs/global_heldout_settings.yaml`); column *j* is the best "
        "response trained for teammate *j* (`evaluation/configs/global_heldout_xp_br.yaml`), "
        "so the diagonal is each teammate paired with its own BR. Cells are means over "
        "64 evaluation episodes. Normalized tables divide each column by that column's "
        "maximum over the held-out set.",
        "",
    ]
    for s in stats:
        lines += [
            f"## {s['title']} (`{s['metric']}`)", "",
            "### Raw", "",
            markdown_table(s["raw"], s["displays"], s["col_names"], ".2f"), "",
            "### Normalized (per-column max)", "",
            markdown_table(s["norm"], s["displays"], s["col_names"], ".2f"), "",
        ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote markdown tables to {path}")


def write_diag_offdiag_report(path, stats):
    """Markdown report: per-task mean of the diagonal (each heldout teammate with
    its own BR) vs. mean of the off-diagonal (cross-play with other teammates'
    BRs), in raw return units."""
    lines = [
        "# Heldout XP: diagonal vs. off-diagonal returns",
        "",
        "For each task, the mean of the XP matrix diagonal (each heldout teammate "
        "paired with its **own** best response) vs. the mean of the off-diagonal "
        "entries (each teammate cross-played with **other** teammates' best "
        "responses). Raw return units (LBF = `returned_episode_returns`, Overcooked "
        "= `base_return`).",
        "",
        "| Task | Mean diagonal (own-BR) | Mean off-diagonal (cross) |",
        "|---|---|---|",
    ]
    for s in stats:
        lines.append(f"| {s['title']} | {s['raw_diag']:.2f} | {s['raw_offdiag']:.2f} |")
    lines.append("")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote diagonal/off-diagonal report to {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir",
                    default=os.path.join(_PROJECT_ROOT, "results/figures/heldout_xp_tables/cache"),
                    help="Directory holding the per-task cached evaluation results.")
    ap.add_argument("--out_dir", default=os.path.join(_PROJECT_ROOT, "results/figures/heldout_xp_tables"),
                    help="Output directory for the tables + heatmaps.")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS.keys()),
                    help="Subset of task keys to process (default: all).")
    ap.add_argument("--recompute-cache", "--recompute_cache", dest="recompute",
                    action="store_true",
                    help="Re-run the XP evaluation and overwrite the cache, even if it exists. "
                         "Requires the task's BR checkpoints (scripts/download_heldout_br.py).")
    args = ap.parse_args()

    heldout = omegaconf.OmegaConf.load(_HELDOUT_YAML)["heldout_set"]
    print(f"Cache dir: {args.cache_dir}")
    print(f"Writing tables to {args.out_dir}\n")
    stats = []
    for task_key in args.tasks:
        if task_key not in TASKS:
            print(f"WARN: unknown task {task_key!r}; known: {list(TASKS)}")
            continue
        stats.append(process_task(task_key, args.cache_dir, args.out_dir, heldout,
                                  args.recompute))
    if stats:
        write_markdown_tables(os.path.join(args.out_dir, "heldout_xp_tables.md"), stats)
        write_diag_offdiag_report(
            os.path.join(args.out_dir, "heldout_xp_diag_offdiag.md"), stats)
    print(f"\nDone. Tables + heatmaps in {args.out_dir}")


if __name__ == "__main__":
    main()
