"""Cluster teammates by their behavioral-feature vectors (features.csv from
scripts/population_diversity/compute_population_diversity.py): agglomerative clustering with a
silhouette sweep over k, per-cluster medoids and distinguishing features, and a
competence-confound check.

Example:
    python scripts/convention_analysis/cluster_conventions.py --features results/pd/lbf/features.csv \
        --set-labels rotate --output-dir results/convention_clusters/lbf
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

log = logging.getLogger("cluster_conventions")

# Columns that are metadata or outcome measures, never convention features.
# mean_final_score is deliberately excluded from the feature space and used only
# for the competence-confound check -- return is an outcome, not a convention.
NON_FEATURE_COLS = {"agent", "env", "num_episodes", "mean_final_score", "mean_episode_length"}
SCORE_COL = "mean_final_score"


def load_features(paths: List[Path], set_labels: Optional[List[str]]) -> pd.DataFrame:
    """Load and concatenate features.csv files, tagging each with its population."""
    if set_labels and len(set_labels) != len(paths):
        raise ValueError(f"--set-labels has {len(set_labels)} entries but --features has {len(paths)}")

    frames = []
    for i, p in enumerate(paths):
        if not p.exists():
            raise FileNotFoundError(f"features file not found: {p}")
        df = pd.read_csv(p)
        df["set"] = set_labels[i] if set_labels else p.parent.name
        frames.append(df)
        log.info("loaded %d teammates from %s (set=%s)", len(df), p, df["set"].iloc[0])

    out = pd.concat(frames, ignore_index=True)
    # Disambiguate identically-named agents coming from different populations.
    if out["agent"].duplicated().any():
        out["agent"] = out["set"] + ":" + out["agent"].astype(str)
    return out


def select_feature_matrix(df: pd.DataFrame, drop_near_constant: bool = True
                          ) -> Tuple[np.ndarray, List[str], List[str]]:
    """Pick numeric feature columns, drop near-constant ones, z-score the rest."""
    feature_cols = [
        c for c in df.columns
        if c not in NON_FEATURE_COLS and c != "set" and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("no numeric feature columns found")

    X = df[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        bad = [feature_cols[j] for j in range(X.shape[1]) if not np.isfinite(X[:, j]).all()]
        raise ValueError(f"non-finite values in feature columns: {bad}")

    dropped: List[str] = []
    if drop_near_constant:
        std = X.std(axis=0)
        keep_mask = std > 1e-12
        dropped = [c for c, k in zip(feature_cols, keep_mask) if not k]
        feature_cols = [c for c, k in zip(feature_cols, keep_mask) if k]
        X = X[:, keep_mask]
        if dropped:
            log.info("dropped %d near-constant features: %s", len(dropped), dropped)

    if X.shape[1] == 0:
        raise ValueError("all features were near-constant; nothing to cluster on")

    # z-score so features on wildly different scales (STAY ~ 400 vs delivery ~ 1)
    # contribute comparably.
    Xz = (X - X.mean(axis=0)) / X.std(axis=0)
    return Xz, feature_cols, dropped


def silhouette_from_distances(D: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient from a precomputed distance matrix (no sklearn dependency)."""
    n = len(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return float("nan")

    sils = np.zeros(n)
    for i in range(n):
        own = labels == labels[i]
        own_others = own.copy()
        own_others[i] = False
        if own_others.sum() == 0:
            sils[i] = 0.0  # singleton
            continue
        a = D[i, own_others].mean()
        b = np.inf
        for c in uniq:
            if c == labels[i]:
                continue
            b = min(b, D[i, labels == c].mean())
        sils[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return float(sils.mean())


def cluster_medoid(D: np.ndarray, idx: np.ndarray) -> int:
    """Index (into the full array) of the cluster member minimizing total in-cluster distance."""
    sub = D[np.ix_(idx, idx)]
    return int(idx[int(np.argmin(sub.sum(axis=1)))])


def distinguishing_features(Xz: np.ndarray, feature_cols: List[str], member_idx: np.ndarray,
                            top_n: int = 5) -> List[Tuple[str, float]]:
    """Features whose in-cluster mean deviates most from the population mean, in z units."""
    means = Xz[member_idx].mean(axis=0)
    order = np.argsort(-np.abs(means))[:top_n]
    return [(feature_cols[j], float(means[j])) for j in order]


def score_ci(values: np.ndarray) -> Tuple[float, Optional[Tuple[float, float]]]:
    """Mean + 95% bootstrap CI via the repo's rliable machinery, if available."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), None
    if values.size < 2:
        return float(values.mean()), None
    try:
        from common.stat_utils import compute_aggregate_stat_and_ci_per_task
        point, interval = compute_aggregate_stat_and_ci_per_task(
            values.reshape(-1, 1), "mean", return_interval_est=True
        )
        return float(np.asarray(point).squeeze()), (
            float(np.asarray(interval).ravel()[0]), float(np.asarray(interval).ravel()[1])
        )
    except Exception as e:  # pragma: no cover - CI is a nicety, never fatal
        log.warning("rliable CI unavailable (%s); reporting mean only", e)
        return float(values.mean()), None


def run(df: pd.DataFrame, metric: str, linkage_method: str, k: Optional[int],
        k_min: int, k_max: int, top_n: int) -> Dict:
    Xz, feature_cols, dropped = select_feature_matrix(df)
    n = Xz.shape[0]
    if n < 3:
        raise ValueError(f"need >=3 teammates to cluster, got {n}")

    D = squareform(pdist(Xz, metric=metric))
    Z = linkage(pdist(Xz, metric=metric), method=linkage_method)

    # Silhouette sweep -- shows the structure is real rather than imposed by a chosen k.
    # cut_tree, not fcluster(criterion="maxclust"): maxclust can silently return FEWER
    # clusters than requested (it thresholds rather than cutting at a fixed count).
    k_hi = min(k_max, n - 1)
    sweep: List[Tuple[int, float]] = []
    for kk in range(max(2, k_min), k_hi + 1):
        lab = cut_tree(Z, n_clusters=kk).ravel() + 1
        sweep.append((kk, silhouette_from_distances(D, lab)))

    if k is None:
        finite = [(kk, s) for kk, s in sweep if np.isfinite(s)]
        if not finite:
            k = 2
            log.warning("silhouette undefined for every k (population too small?); "
                        "defaulting to k=2 -- treat the partition as unvalidated")
        else:
            k = max(finite, key=lambda t: t[1])[0]
            log.info("auto-selected k=%d (best silhouette %.3f)", k, dict(sweep)[k])

    labels = cut_tree(Z, n_clusters=k).ravel() + 1
    order = leaves_list(Z)

    clusters = []
    for c in sorted(np.unique(labels)):
        member_idx = np.where(labels == c)[0]
        medoid = cluster_medoid(D, member_idx)
        scores = df[SCORE_COL].to_numpy()[member_idx] if SCORE_COL in df.columns else np.array([])
        mean_score, ci = score_ci(scores)
        clusters.append({
            "cluster": int(c),
            "size": int(len(member_idx)),
            "members": [str(x) for x in df["agent"].to_numpy()[member_idx]],
            "sets": sorted({str(x) for x in df["set"].to_numpy()[member_idx]}),
            "medoid": str(df["agent"].to_numpy()[medoid]),
            "mean_return": mean_score,
            "return_ci": ci,
            "distinguishing": distinguishing_features(Xz, feature_cols, member_idx, top_n),
        })

    # Competence confound: if between-cluster return variance dominates, the clustering
    # is recovering skill, not convention.
    eta_sq = float("nan")
    if SCORE_COL in df.columns:
        y = df[SCORE_COL].to_numpy(dtype=np.float64)
        if y.std() > 1e-12:
            grand = y.mean()
            ss_between = sum(len(np.where(labels == c)[0]) * (y[labels == c].mean() - grand) ** 2
                             for c in np.unique(labels))
            ss_total = ((y - grand) ** 2).sum()
            eta_sq = float(ss_between / ss_total) if ss_total > 0 else float("nan")

    return {
        "k": int(k), "labels": labels, "sweep": sweep, "clusters": clusters,
        "feature_cols": feature_cols, "dropped": dropped, "order": order,
        "eta_sq_return": eta_sq, "n": n, "metric": metric, "linkage": linkage_method,
    }


def write_markdown(res: Dict, df: pd.DataFrame, out: Path) -> None:
    L: List[str] = []
    L.append("# Convention clusters\n")
    L.append(f"- teammates: **{res['n']}**  |  features used: **{len(res['feature_cols'])}**"
             f"  |  distance: `{res['metric']}`  |  linkage: `{res['linkage']}`")
    L.append(f"- selected **k = {res['k']}**")
    if res["dropped"]:
        L.append(f"- dropped {len(res['dropped'])} near-constant features: "
                 f"{', '.join(f'`{d}`' for d in res['dropped'])}")
    L.append("")

    L.append("## Silhouette sweep\n")
    L.append("| k | mean silhouette |")
    L.append("|---|---|")
    for kk, s in res["sweep"]:
        mark = "  **<- selected**" if kk == res["k"] else ""
        L.append(f"| {kk} | {s:.3f}{mark} |")
    L.append("")
    L.append("> Silhouette ranges from -1 to 1; values near 0 mean the clusters overlap heavily "
             "and the partition is weakly supported.\n")

    eta = res["eta_sq_return"]
    L.append("## Competence-confound check\n")
    if np.isfinite(eta):
        L.append(f"Fraction of return variance explained by cluster identity (eta^2): **{eta:.3f}**.")
        L.append("")
        L.append("> High eta^2 means the clustering is largely recovering *how good* teammates are "
                 "rather than *what convention* they play. Low eta^2 supports a convention reading.\n")
    else:
        L.append("Return variance unavailable or degenerate; confound check skipped.\n")

    L.append("## Clusters\n")
    L.append("| cluster | size | populations | medoid (record this one) | mean return [95% CI] |")
    L.append("|---|---|---|---|---|")
    for c in res["clusters"]:
        ci = c["return_ci"]
        ci_s = f"{c['mean_return']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{c['mean_return']:.2f}"
        L.append(f"| {c['cluster']} | {c['size']} | {', '.join(c['sets'])} | `{c['medoid']}` | {ci_s} |")
    L.append("")

    L.append("## Distinguishing features per cluster\n")
    L.append("Deviation of the cluster mean from the population mean, in standard deviations.\n")
    for c in res["clusters"]:
        L.append(f"### Cluster {c['cluster']} (n={c['size']}, medoid `{c['medoid']}`)\n")
        L.append("| feature | z-deviation |")
        L.append("|---|---|")
        for name, z in c["distinguishing"]:
            L.append(f"| `{name}` | {z:+.2f} |")
        L.append("")
        L.append(f"Members: {', '.join('`' + m + '`' for m in c['members'])}\n")
        L.append("_Convention description (fill in after watching the medoid rollout):_ TODO\n")

    out.write_text("\n".join(L))
    log.info("wrote %s", out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", nargs="+", required=True, type=Path,
                   help="One or more features.csv paths (e.g. the ROTATE set and the eval set).")
    p.add_argument("--set-labels", nargs="+", default=None,
                   help="Population label per --features entry (e.g. rotate eval).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--metric", default="cosine", choices=["cosine", "euclidean", "correlation"],
                   help="Distance on z-scored features. cosine matches the PD cosine heatmap.")
    p.add_argument("--linkage", default="average", choices=["average", "complete", "single", "ward"],
                   help="ward requires --metric euclidean.")
    p.add_argument("--k", type=int, default=None, help="Number of clusters; default = best silhouette.")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--top-n", type=int, default=5, help="Distinguishing features to list per cluster.")
    p.add_argument("--exclude", nargs="*", default=None,
                   help="Substrings; any teammate whose name contains one is dropped before "
                        "clustering. Use to remove degenerate (e.g. all-noop) teammates, which "
                        "otherwise dominate the top-level split as pure outliers.")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.linkage == "ward" and args.metric != "euclidean":
        p.error("--linkage ward requires --metric euclidean")

    df = load_features(args.features, args.set_labels)
    if args.exclude:
        mask = df["agent"].apply(lambda a: not any(s in str(a) for s in args.exclude))
        dropped_names = df.loc[~mask, "agent"].tolist()
        if dropped_names:
            log.info("excluded %d teammates: %s", len(dropped_names), dropped_names)
        df = df[mask].reset_index(drop=True)

    res = run(df, args.metric, args.linkage, args.k, args.k_min, args.k_max, args.top_n)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_df = df[["agent", "set"]].copy()
    out_df["cluster"] = res["labels"]
    if SCORE_COL in df.columns:
        out_df[SCORE_COL] = df[SCORE_COL]
    out_df.to_csv(args.output_dir / "clusters.csv", index=False)
    write_markdown(res, df, args.output_dir / "cluster_summary.md")

    print(f"\nk={res['k']}  n={res['n']}  features={len(res['feature_cols'])}")
    for c in res["clusters"]:
        print(f"  cluster {c['cluster']}: n={c['size']:2d}  medoid={c['medoid']}")
    print(f"\nwrote {args.output_dir}/clusters.csv and cluster_summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
