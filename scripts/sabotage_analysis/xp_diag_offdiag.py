"""Diagonal vs off-diagonal summary of a teammate x BR cross-play matrix: mean own-BR and cross-BR
return with bootstrap CIs over teammates, the off/own ratio, and per-teammate incompatible-cell
counts. Teammates with own-BR return ~0 are dropped.

Usage:
    PYTHONPATH=$PWD python scripts/sabotage_analysis/xp_diag_offdiag.py \
        --npz rotate=results/sabotage/xp/rotate_cc.npz traj_regret=results/sabotage/xp/treg_cc.npz \
        --metric base_return --out-md results/sabotage/xp/report_cc.md
"""
import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from common.stat_utils import compute_aggregate_stat_and_ci_per_task


def ci(vec):
    """95% bootstrap CI of the mean over teammates for a 1-D vector."""
    v = np.asarray(vec, dtype=float).reshape(-1, 1)
    pt, iv = compute_aggregate_stat_and_ci_per_task(v, "mean", return_interval_est=True)
    return float(np.asarray(pt).squeeze()), np.asarray(iv).reshape(-1)


def analyze(label, path, metric, incompat_frac=0.5, min_diag=1e-6):
    d = np.load(path, allow_pickle=True)
    names = [str(x) for x in d["row_names"]]
    metric_names = [str(m) for m in d["metric_names"]]
    if metric not in metric_names:
        raise KeyError(f"{metric} not in {metric_names} for {path}")
    A = np.asarray(d[metric], dtype=float)      # (tm, br, eps)
    M = A.mean(axis=2)                           # (tm, br) mean over episodes
    n = min(M.shape[0], M.shape[1])
    M = M[:n, :n]
    names = names[:n]

    diag = np.diag(M).copy()
    keep = diag > min_diag
    dropped = [names[i] for i in range(n) if not keep[i]]
    if dropped:
        print(f"[{label}] dropping {len(dropped)} collapsed teammate(s) "
              f"(own-BR ~0): {dropped}", flush=True)
    # Drop collapsed teammates from BOTH axes: a collapsed teammate's BR is also
    # degenerate, so leaving its column in would depress everyone's off-diagonal.
    idx = np.flatnonzero(keep)
    M = M[np.ix_(idx, idx)]
    names = [names[i] for i in idx]
    n = len(idx)
    diag = np.diag(M).copy()

    off_mask = ~np.eye(n, dtype=bool)
    off_per_tm = (M * off_mask).sum(1) / max(n - 1, 1)   # mean cross-BR return per teammate
    ratio_per_tm = off_per_tm / diag                     # per-teammate breadth

    diag_pt, diag_ci = ci(diag)
    off_pt, off_ci = ci(off_per_tm)
    ratio_pt, ratio_ci = ci(ratio_per_tm)
    # aggregate ratio (mean off-diagonal / mean diagonal) -- less sensitive to
    # per-teammate division noise than the mean of per-teammate ratios
    agg_ratio = off_pt / diag_pt

    incompat = (M < incompat_frac * diag[:, None]) & off_mask
    pct_incompat = 100.0 * incompat.sum() / max(off_mask.sum(), 1)

    return {
        "label": label, "n": n, "names": names, "M": M,
        "diag": diag, "off_per_tm": off_per_tm, "ratio_per_tm": ratio_per_tm,
        "diag_pt": diag_pt, "diag_ci": diag_ci,
        "off_pt": off_pt, "off_ci": off_ci,
        "ratio_pt": ratio_pt, "ratio_ci": ratio_ci, "agg_ratio": agg_ratio,
        "pct_incompat": pct_incompat, "dropped": dropped,
    }


def build_report(results, metric, incompat_frac):
    L = [f"# Cross-play breadth: diagonal vs off-diagonal — metric `{metric}`\n",
         "Diagonal = teammate with its OWN co-trained BR. Off-diagonal = that teammate "
         "with every OTHER teammate's BR (mean). **off/own** is the breadth ratio: 1.0 = "
         "fully general, ~0 = handshake-locked. CIs are 95% bootstrap over teammates.\n",
         "| method | n | own-BR (diag) [95% CI] | cross-BR (off-diag) [95% CI] | off/own | "
         f"% cells < {incompat_frac:g}x own |",
         "|---|---|---|---|---|---|"]
    for r in results:
        L.append(
            f"| **{r['label']}** | {r['n']} | "
            f"{r['diag_pt']:.3f} [{r['diag_ci'][0]:.3f}, {r['diag_ci'][1]:.3f}] | "
            f"{r['off_pt']:.3f} [{r['off_ci'][0]:.3f}, {r['off_ci'][1]:.3f}] | "
            f"**{r['agg_ratio']:.3f}** | {r['pct_incompat']:.1f}% |")

    for r in results:
        L.append(f"\n## Per-teammate — {r['label']}"
                 + (f"  (dropped collapsed: {', '.join(r['dropped'])})" if r["dropped"] else ""))
        L.append("\n| teammate | own-BR | mean cross-BR | off/own |")
        L.append("|---|---|---|---|")
        order = np.argsort(r["ratio_per_tm"])
        for i in order:
            L.append(f"| {r['names'][i]} | {r['diag'][i]:.3f} | {r['off_per_tm'][i]:.3f} "
                     f"| {r['ratio_per_tm'][i]:.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True, help="label=path.npz entries")
    ap.add_argument("--metric", default="base_return")
    ap.add_argument("--incompat-frac", type=float, default=0.5)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    results = [analyze(*spec.split("=", 1), metric=args.metric,
                       incompat_frac=args.incompat_frac) for spec in args.npz]
    rep = build_report(results, args.metric, args.incompat_frac)
    os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write(rep)
    print(rep)
    print(f"Saved {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
