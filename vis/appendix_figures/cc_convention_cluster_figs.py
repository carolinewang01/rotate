"""Paper-ready Counter Circuit ROTATE convention-cluster figures.

Inputs (under RESULTS_DIR, default results/): the features.csv written by
scripts/population_diversity/compute_population_diversity.py and the clusters.csv
written by scripts/convention_analysis/cluster_conventions.py (agglomerative, cosine,
average linkage, k=7 chosen by silhouette). Reproduces the feature pipeline of
cluster_conventions.py: numeric cols minus metadata, drop near-constant, z-score.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vis.plot_globals import RESULTS_DIR  # noqa: E402
W = Path(RESULTS_DIR)
OUT = W / "figures/appendix"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
})

# Okabe-Ito colorblind-safe palette (7 clusters)
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]

NON_FEATURE = {"agent", "env", "num_episodes", "mean_final_score", "mean_episode_length"}

feats = pd.read_csv(W / "pd_rotate_cc/overcooked-counter_circuit_rotate_brpaired/features.csv")
clus = pd.read_csv(W / "convention_clusters/cc_rotate/clusters.csv")
feats = feats.set_index("agent").loc[clus["agent"]].reset_index()
labels = clus["cluster"].to_numpy()
names = clus["agent"].tolist()
short = [n.replace("rotate_conf (0, ", "").replace(")", "") for n in names]

cols = [c for c in feats.columns if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(feats[c])]
X = feats[cols].to_numpy(float)
keep = X.std(axis=0) > 1e-12
X = X[:, keep]
Xz = (X - X.mean(axis=0)) / X.std(axis=0)

d = pdist(Xz, metric="cosine")
D = squareform(d)
Z = linkage(d, method="average")
order = leaves_list(Z)

uniq = sorted(np.unique(labels))
color_of = {c: OI[i] for i, c in enumerate(uniq)}
medoids = {c: int(np.where(labels == c)[0][np.argmin(D[np.ix_(np.where(labels == c)[0], np.where(labels == c)[0])].sum(axis=1))]) for c in uniq}

medoid_set = set(medoids.values())
star = [s + "*" if i in medoid_set else s for i, s in enumerate(short)]

def mds_2d(D):
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    B = (B + B.T) / 2
    vals, vecs = np.linalg.eigh(B)
    top = np.argsort(vals)[::-1][:2]
    return vecs[:, top] * np.sqrt(np.clip(vals[top], 0, None))

# ---- Figure: heatmap (leaf-ordered, cluster boundaries) + MDS scatter ----
fig = plt.figure(figsize=(5.2, 2.75))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.45,
                      left=0.07, right=0.98, top=0.90, bottom=0.24)

ax = fig.add_subplot(gs[0, 0])
Dr = D[np.ix_(order, order)]
im = ax.imshow(Dr, cmap="viridis", vmin=0, interpolation="nearest")
lab_o = labels[order]
bounds = [i for i in range(1, len(order)) if lab_o[i] != lab_o[i - 1]]
for b in bounds:
    ax.axhline(b - 0.5, color="white", lw=0.8)
    ax.axvline(b - 0.5, color="white", lw=0.8)
ax.set_xticks(range(len(order)))
ax.set_yticks(range(len(order)))
ax.set_xticklabels([star[i] for i in order], fontsize=6)
ax.set_yticklabels([star[i] for i in order], fontsize=6)
for t, i in zip(ax.get_xticklabels(), order):
    t.set_color(color_of[labels[i]])
    if i in medoid_set:
        t.set_fontweight("bold")
for t, i in zip(ax.get_yticklabels(), order):
    t.set_color(color_of[labels[i]])
    if i in medoid_set:
        t.set_fontweight("bold")
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=6, length=2)
cb.set_label("cosine distance", fontsize=7)
ax.set_title("(a) Cosine distances (leaf-ordered)", fontsize=8)

ax2 = fig.add_subplot(gs[0, 1])
XY = mds_2d(D)
for c in uniq:
    m = labels == c
    ax2.scatter(XY[m, 0], XY[m, 1], s=28, color=color_of[c], edgecolor="white",
                linewidth=0.4, zorder=3, label=f"C{c} (n={int(m.sum())})")
for c in uniq:
    mi = medoids[c]
    ax2.scatter(XY[mi, 0], XY[mi, 1], s=90, facecolor="none", edgecolor="black",
                linewidth=1.0, zorder=4)
for i, s in enumerate(short):
    if i in medoid_set:
        off = (-14, -4) if s == "7" else (6, 4)
        ax2.annotate(s, (XY[i, 0], XY[i, 1]), fontsize=7, fontweight="bold",
                     xytext=off, textcoords="offset points", color="black")
    else:
        ax2.annotate(s, (XY[i, 0], XY[i, 1]), fontsize=5.5, xytext=(3, 2),
                     textcoords="offset points", color="0.25")
ax2.set_title("(b) MDS embedding", fontsize=8)
ax2.set_xlabel("MDS-1", fontsize=7)
ax2.set_ylabel("MDS-2", fontsize=7)
ax2.tick_params(labelsize=6)
fig.legend(*ax2.get_legend_handles_labels(), frameon=False, ncol=7, fontsize=6.5,
           handletextpad=0.1, columnspacing=0.7, loc="lower center",
           bbox_to_anchor=(0.5, -0.005))
fig.text(0.5, 0.075, "bold* / black ring = cluster medoid (representative teammate)",
         ha="center", fontsize=6.5, color="0.3")
fig.savefig(OUT / "cc_rotate_clusters.pdf")
fig.savefig(OUT / "cc_rotate_clusters.png", dpi=250)
plt.close(fig)

# ---- Dendrogram (separate small figure) ----
fig2, axd = plt.subplots(figsize=(5.0, 1.7))
dendrogram(Z, labels=star, ax=axd, color_threshold=0, above_threshold_color="0.5",
           leaf_font_size=7)
for lbl in axd.get_xticklabels():
    idx = star.index(lbl.get_text())
    lbl.set_color(color_of[labels[idx]])
    if idx in medoid_set:
        lbl.set_fontweight("bold")
        lbl.set_fontsize(8)
axd.text(0.995, 0.95, "bold* = cluster medoid", transform=axd.transAxes,
         ha="right", va="top", fontsize=6.5, color="0.3")
axd.set_ylabel("merge distance", fontsize=7)
axd.tick_params(axis="y", labelsize=6)
for s in ("top", "right"):
    axd.spines[s].set_visible(False)
fig2.tight_layout(pad=0.3)
fig2.savefig(OUT / "cc_rotate_dendrogram.pdf")
fig2.savefig(OUT / "cc_rotate_dendrogram.png", dpi=250)

# ---- Standalone MDS figure (medoids labeled with convention descriptors) ----
# Convention descriptors, assigned by watching each cluster's medoid replays
# (scripts/convention_analysis/record_cc_medoid_replays.py).
DESCRIPTOR = {1: "onion specialist (left path)", 2: "handoff receiver",
              3: "onion specialist (clockwise)", 4: "independent (left path)",
              5: "handoff giver", 6: "onion specialist (right path)",
              7: "independent + occasional passer (clockwise)"}
# per-cluster label offset (points) and horizontal alignment, tuned to the layout
LBL = {4: ((0, 9), "center"), 3: ((-10, 4), "right"), 7: ((8, 10), "center"),
       2: ((0, 10), "center"), 1: ((0, 10), "center"), 6: ((0, 10), "center"),
       5: ((-10, -3), "right")}

fig3, ax3 = plt.subplots(figsize=(4.8, 3.9))
fig3.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.21)
for c in uniq:
    m = labels == c
    ax3.scatter(XY[m, 0], XY[m, 1], s=32, color=color_of[c], edgecolor="white",
                linewidth=0.4, zorder=3, label=f"Cluster {c}")
for c in uniq:
    mi = medoids[c]
    ax3.scatter(XY[mi, 0], XY[mi, 1], s=100, facecolor="none", edgecolor="black",
                linewidth=0.7, zorder=4)
    off, ha = LBL[c]
    ax3.annotate(DESCRIPTOR[c], (XY[mi, 0], XY[mi, 1]), xytext=off,
                 textcoords="offset points", ha=ha, fontsize=7.5,
                 fontweight="normal", color="black", zorder=5)
ax3.set_xlim(XY[:, 0].min() - 0.28, XY[:, 0].max() + 0.42)
ax3.set_ylim(XY[:, 1].min() - 0.12, XY[:, 1].max() + 0.14)
ax3.set_title("Counter Circuit: MDS Embedding", fontsize=9)
ax3.set_xlabel("MDS Dimension 1", fontsize=8)
ax3.set_ylabel("MDS Dimension 2", fontsize=8)
ax3.tick_params(labelsize=7)
ax3.legend(frameon=False, ncol=4, fontsize=7, handletextpad=0.2, columnspacing=0.9,
           loc="upper center", bbox_to_anchor=(0.5, -0.14))
fig3.savefig(OUT / "cc_rotate_mds.pdf")
fig3.savefig(OUT / "cc_rotate_mds.png", dpi=250)
plt.close(fig3)

print("features used:", Xz.shape, "clusters:", {c: int((labels == c).sum()) for c in uniq})
print("medoids:", {c: names[m] for c, m in medoids.items()})
