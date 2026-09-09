"""Appendix figure: XP heatmaps for ROTATE co-trained teammate/BR populations
(LBF + Counter Circuit), raw return units.

Input npz files are produced by scripts/fast_xp_matrix.py with
the heldout_xp_rotate_{lbf,cc} eval configs;
64 eval episodes per cell. LBF uses the returned_episode_returns metric, CC uses
base_return (return without reward shaping). All teammate iterations are plotted by
default; --drop_degenerate optionally removes teammates with a (near-)zero self-play
diagonal from both axes.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
OUT = os.path.join(REPO, "results/figures/appendix")

CMAP = LinearSegmentedColormap.from_list(
    "magma_trunc", plt.get_cmap("magma")(np.linspace(0.15, 0.97, 256)))


def load(npz_path, metric, drop_degenerate=False):
    d = np.load(npz_path, allow_pickle=True)
    M = d[metric].mean(axis=-1)  # (teammate, BR, episodes) -> mean over episodes
    if not drop_degenerate:
        return M, np.arange(M.shape[0])
    diag = np.diag(M)
    keep = diag > max(1e-6, 0.01 * diag.max())
    return M[np.ix_(keep, keep)], np.where(keep)[0]


def panel(ax, fig, M, idx, title):
    im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=M.max() * 1.1, aspect="equal")
    n = M.shape[0]
    ticks = [i for i in range(n) if idx[i] % 5 == 0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(idx[i]) for i in ticks], fontsize=7)
    ax.set_yticklabels([str(idx[i]) for i in ticks], fontsize=7)
    ax.set_xlabel("Best response (OEL Iteration)")
    ax.set_ylabel("Teammate (OEL Iteration)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Return", fontsize=7)
    cbar.ax.tick_params(labelsize=7)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lbf_npz", required=True, help="xp_matrix_raw.npz from scripts/fast_xp_matrix.py on lbf")
    p.add_argument("--cc_npz", required=True, help="xp_matrix_raw.npz from scripts/fast_xp_matrix.py on counter_circuit")
    p.add_argument("--drop_degenerate", action="store_true",
                   help="drop teammates with a (near-)zero self-play diagonal")
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, (path, metric, title) in zip(axes, [
            (args.lbf_npz, "returned_episode_returns", "LBF"),
            (args.cc_npz, "base_return", "Counter Circuit")]):
        M, idx = load(path, metric, drop_degenerate=args.drop_degenerate)
        panel(ax, fig, M, idx, title)
        diag = np.diag(M)
        off = M[~np.eye(M.shape[0], dtype=bool)]
        print(f"{title}: n={M.shape[0]} diag={diag.mean():.3f} offdiag={off.mean():.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "xp_matrices_lbf_cc.pdf"))
    fig.savefig(os.path.join(OUT, "xp_matrices_lbf_cc.png"), dpi=160)
