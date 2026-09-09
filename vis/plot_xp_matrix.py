"""Visualize + summarize a ROTATE teammate x BR cross-play (XP) matrix.

Consumes the xp_matrix_raw.npz from evaluation/generate_xp_matrix.py
(rows = teammates, cols = best responses; teammate[i] and BR[i] are paired,
so the diagonal is each teammate with its own BR). Produces raw and clustered
heatmaps, a normalized-by-own-BR heatmap, and printed summary stats.

Usage:
  python vis/plot_xp_matrix.py --npz <run_dir>/xp_matrix_raw.npz \
      [--metric returned_episode_returns] [--incompat-frac 0.5]
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt


def load_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    row_names = [str(x) for x in data["row_names"]]
    col_names = [str(x) for x in data["col_names"]]
    metric_names = [str(x) for x in data["metric_names"]]
    mats = {m: np.asarray(data[m]) for m in metric_names}  # each (R, C, num_eps)
    return row_names, col_names, metric_names, mats


def cluster_permutation(mat):
    """Return a row permutation that groups teammates with similar row profiles.

    Falls back to identity if scipy is unavailable. The same permutation is
    applied to rows and columns so the paired diagonal is preserved.
    """
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import pdist
    except Exception as exc:  # pragma: no cover
        print(f"[warn] scipy unavailable ({exc}); skipping clustering reorder.")
        return np.arange(mat.shape[0])
    # distance between teammates by their (row, col) behavioral profile
    feats = np.concatenate([mat, mat.T], axis=1)
    feats = np.nan_to_num(feats)
    if feats.shape[0] < 3:
        return np.arange(mat.shape[0])
    dist = pdist(feats, metric="correlation")
    dist = np.nan_to_num(dist)
    order = leaves_list(linkage(dist, method="average"))
    return np.asarray(order)


def summarize(mat, incompat_frac):
    """Summary stats on a (R, C) matrix where diagonal = own-BR pairing."""
    R, C = mat.shape
    n = min(R, C)
    diag = np.array([mat[i, i] for i in range(n)])
    off_mask = ~np.eye(n, dtype=bool)
    off = mat[:n, :n][off_mask]
    # incompatibility: an off-diagonal BR that recovers < frac of the teammate's
    # own-BR return counts as convention-incompatible with that teammate.
    denom = diag[:, None].repeat(n, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(denom > 1e-9, mat[:n, :n] / denom, np.nan)
    off_ratio = ratio[off_mask]
    incompat_rate = float(np.mean(off_ratio < incompat_frac))
    return {
        "n": int(n),
        "mean_diag_ownBR": float(np.mean(diag)),
        "mean_offdiag_cross": float(np.mean(off)),
        "br_advantage_gap": float(np.mean(diag) - np.mean(off)),
        "mean_offdiag_ratio_to_ownBR": float(np.nanmean(off_ratio)),
        f"incompat_rate_below_{incompat_frac}": incompat_rate,
    }


def draw_heatmap(mat, row_names, col_names, title, out_path, cmap, vmin=None, vmax=None, cbar_label=""):
    R, C = mat.shape
    fig, ax = plt.subplots(figsize=(max(6, C * 0.35), max(5, R * 0.35)))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(C))
    ax.set_xticklabels(col_names, rotation=90, fontsize=5)
    ax.set_yticks(range(R))
    ax.set_yticklabels(row_names, fontsize=5)
    ax.set_xlabel("Best response (column)")
    ax.set_ylabel("Teammate (row)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to xp_matrix_raw.npz")
    ap.add_argument("--metric", default=None, help="Metric to plot (default: all in the npz).")
    ap.add_argument("--incompat-frac", type=float, default=0.5,
                    help="Off-diagonal return < frac*own-BR counts as incompatible.")
    ap.add_argument("--out-dir", default=None, help="Output dir (default: alongside npz).")
    args = ap.parse_args()

    row_names, col_names, metric_names, mats = load_npz(args.npz)
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.npz), "xp_figs")
    metrics = [args.metric] if args.metric else metric_names

    all_stats = {}
    for metric in metrics:
        if metric not in mats:
            print(f"[warn] metric {metric!r} not in npz (have {metric_names}); skipping.")
            continue
        mat = np.nanmean(mats[metric], axis=-1)  # (R, C) mean over episodes

        stats = summarize(mat, args.incompat_frac)
        all_stats[metric] = stats
        print(f"\n=== {metric} ===")
        for k, v in stats.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

        draw_heatmap(mat, row_names, col_names,
                     f"ROTATE XP: {metric} (raw)\nrows=teammates, cols=BRs, diagonal=own BR",
                     os.path.join(out_dir, f"xp_{metric}_raw.pdf"),
                     cmap="viridis", cbar_label=metric)

        perm = cluster_permutation(mat)
        mat_c = mat[np.ix_(perm, perm)]
        rn = [row_names[i] for i in perm]
        cn = [col_names[i] for i in perm]

        draw_heatmap(mat_c, rn, cn,
                     f"ROTATE XP: {metric} (clustered)\nrows=teammates, cols=BRs, diagonal=own BR",
                     os.path.join(out_dir, f"xp_{metric}_clustered.pdf"),
                     cmap="viridis", cbar_label=metric)

        n = min(mat.shape)
        diag = np.array([mat[i, i] for i in range(n)])
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.where(diag[:, None] > 1e-9, mat[:n, :n] / diag[:, None], np.nan)
        norm_c = norm[np.ix_(perm[perm < n], perm[perm < n])] if (perm < n).all() else norm
        draw_heatmap(norm_c, rn, cn,
                     f"ROTATE XP: {metric} normalized by own-BR (clustered)\n1.0 = teammate's own BR return",
                     os.path.join(out_dir, f"xp_{metric}_ownBRnorm_clustered.pdf"),
                     cmap="magma", vmin=0.0, vmax=1.0, cbar_label="fraction of own-BR return")

    stats_path = os.path.join(out_dir, "xp_summary_stats.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSaved summary stats to {stats_path}")


if __name__ == "__main__":
    main()
