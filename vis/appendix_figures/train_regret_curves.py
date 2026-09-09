"""Appendix figure: per-update train regret (Losses/TrainRegret) during ROTATE
teammate training phases, all 6 tasks.

Fetch once with --fetch (needs the runs' wandb logs; slow), then plot from the cached pkl.
Output: train_regret_curves.pdf (goes to paper figures/ as train_regret_curves.pdf).
"""
import argparse
import os
import sys
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})

# Per-task ROTATE run (results/<task>/rotate/paper, newest timestamp). The curve is
# read from the run's wandb summary directory with --fetch, then cached as a pkl.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from vis.plot_globals import RESULTS_DIR, wandb_run_path  # noqa: E402
TASK_DIRS = {
    "lbf": "lbf",
    "cramped_room": "overcooked-v1/cramped_room",
    "asymm_advantages": "overcooked-v1/asymm_advantages",
    "counter_circuit": "overcooked-v1/counter_circuit",
    "coord_ring": "overcooked-v1/coord_ring",
    "forced_coord": "overcooked-v1/forced_coord",
}
ORDER = [
    ("lbf", "LBF", 30),
    ("cramped_room", "Cramped Room", 30),
    ("asymm_advantages", "Asymm. Advantages", 30),
    ("counter_circuit", "Counter Circuit", 20),
    ("coord_ring", "Coord. Ring", 20),
    ("forced_coord", "Forced Coord.", 20),
]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "../../results/figures/appendix")
CACHE = os.path.join(OUT_DIR, "train_regret_series.pkl")


def _run_dir(task):
    parent = os.path.join(RESULTS_DIR, TASK_DIRS[task], "rotate", "paper")
    runs = sorted(d for d in os.listdir(parent) if os.path.isdir(os.path.join(parent, d)))
    return os.path.join(parent, runs[-1])



def fetch():
    import wandb
    api = wandb.Api(timeout=120)
    data = {}
    for task in TASK_DIRS:
        rid = wandb_run_path(_run_dir(task))
        run = api.run(rid)
        vals = [row["Losses/TrainRegret"]
                for row in run.scan_history(keys=["Losses/TrainRegret"])]
        data[task] = np.array(vals)
        print(task, rid, len(vals))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(data, f)


def plot():
    with open(CACHE, "rb") as f:
        data = pickle.load(f)
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.2))
    for ax, (key, title, iters) in zip(axes.flat, ORDER):
        reg = np.asarray(data[key])
        x = np.arange(len(reg)) / (len(reg) / iters)
        w = max(5, len(reg) // 1500)
        smooth = np.convolve(reg, np.ones(w) / w, mode="same")
        ax.plot(x, reg, lw=0.3, alpha=0.25, color="tab:blue")
        ax.plot(x, smooth, lw=1.0, color="tab:blue")
        ax.axhline(0, ls="--", lw=0.7, color="gray")
        ax.set_title(title)
        ax.set_xlabel("OEL Iteration")
        ax.set_ylabel("Train Regret")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        print(f"{title}: n={len(reg)}, frac_neg={(reg < 0).mean():.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "train_regret_curves.pdf"))
    fig.savefig(os.path.join(OUT_DIR, "train_regret_curves.png"), dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.fetch or not os.path.exists(CACHE):
        fetch()
    plot()
