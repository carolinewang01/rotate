"""Appendix figure: XP heatmaps for the heldout evaluation teammate/BR sets.

Reads the direct-compute XP matrices in results/figures/heldout_xp_tables/*_xp_raw.csv
(see docs/reproducibility.md for how those are generated).
Tick labels are the evaluation-teammate names as used in the radar-chart legends.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
SRC = os.path.join(REPO, "results/figures/heldout_xp_tables")
OUT = os.path.join(REPO, "results/figures/appendix")

TASKS = [
    ("lbf_xp_raw.csv", "LBF"),
    ("overcooked-v1_cramped_room_xp_raw.csv", "Cramped Room"),
    ("overcooked-v1_asymm_advantages_xp_raw.csv", "Asymm. Advantages"),
    ("overcooked-v1_counter_circuit_xp_raw.csv", "Counter Circuit"),
    ("overcooked-v1_coord_ring_xp_raw.csv", "Coord. Ring"),
    ("overcooked-v1_forced_coord_xp_raw.csv", "Forced Coord."),
]

CMAP = LinearSegmentedColormap.from_list(
    "magma_trunc", plt.get_cmap("magma")(np.linspace(0.15, 0.97, 256)))


def load(fname):
    df = pd.read_csv(os.path.join(SRC, fname), index_col=0)
    M = df.values.astype(float)
    names = list(df.index)
    diag = np.diag(M)
    keep = diag > max(1e-6, 0.01 * diag.max())
    M = M[np.ix_(keep, keep)]
    names = [n for n, k in zip(names, keep) if k]
    return M, names


def panel(ax, fig, M, title, names, show_xlabel, show_ylabel):
    im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=M.max() * 1.1, aspect="equal")
    n = M.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(names, fontsize=6.5)
    if show_xlabel:
        ax.set_xlabel("Best response", fontsize=10)
    if show_ylabel:
        ax.set_ylabel("Evaluation teammate", fontsize=10)
    ax.set_title(title, fontsize=11)
    vmax = M.max() * 1.1
    fmt = "%.2f" if M.max() < 10 else "%.0f"
    for i in range(n):
        for j in range(n):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            shade = v / vmax if vmax > 0 else 0.0
            color = "white" if shade < 0.5 else "black"
            ax.text(j, i, fmt % v, ha="center", va="center",
                    fontsize=5.2, color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Return", fontsize=7)
    cbar.ax.tick_params(labelsize=7)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0))
    for i, (ax, (fname, title)) in enumerate(zip(axes.flat, TASKS)):
        M, names = load(fname)
        panel(ax, fig, M, title, names,
              show_xlabel=(i // 3 == 1), show_ylabel=(i % 3 == 0))
        diag = np.diag(M)
        off = M[~np.eye(M.shape[0], dtype=bool)]
        print(f"{title}: n={M.shape[0]} diag={diag.mean():.2f} offdiag={off.mean():.2f}")
    fig.tight_layout(w_pad=0.4, h_pad=0.1)
    fig.savefig(os.path.join(OUT, "heldout_xp_all_tasks.pdf"))
    fig.savefig(os.path.join(OUT, "heldout_xp_all_tasks.png"), dpi=160)
