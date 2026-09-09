"""Summarize epsilon-perturbation curves from perturb_robustness.py: per-method return vs epsilon
with bootstrap CIs over teammates, normalized retention R(eps)/R(0), per-teammate fragility
(eps_half), a markdown report, and an optional plot.

Usage:
    PYTHONPATH=$PWD python scripts/sabotage_analysis/analyze_perturb.py \
        --npz rotate=results/sabotage/rotate_cc/perturb.npz brdiv=results/sabotage/brdiv_cc/perturb.npz \
        --metric base_return --out-md results/sabotage/perturb_report.md --out-plot results/figures/perturb_curves.pdf
"""
import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from common.stat_utils import compute_aggregate_stat_and_ci_per_task


def load_method(path, metric):
    d = np.load(path, allow_pickle=True)
    metric_names = [str(m) for m in d["metric_names"]]
    if metric not in metric_names:
        raise KeyError(f"{metric} not in {metric_names} for {path}")
    eps = np.asarray(d["epsilons"], dtype=float)          # (E,)
    arr = np.asarray(d[metric], dtype=float)              # (E, num_tm, num_eps)
    tm_names = [str(t) for t in d["teammate_names"]]
    return eps, arr, tm_names


def per_teammate_mean(arr):
    """(E, num_tm, num_eps) -> (num_tm, E) mean over episodes."""
    return arr.mean(axis=2).T  # (num_tm, E)


def ci_over_teammates(tm_by_eps):
    """tm_by_eps: (num_tm, E) -> point (E,), lo (E,), hi (E,) bootstrapped over tm."""
    point, interval = compute_aggregate_stat_and_ci_per_task(
        tm_by_eps, "mean", return_interval_est=True)
    return np.asarray(point), np.asarray(interval)[:, 0], np.asarray(interval)[:, 1]


def eps_half(eps, retention_row):
    """smallest epsilon at which retention drops below 0.5 (linear interp); nan if never."""
    below = retention_row < 0.5
    if not below.any():
        return float("nan")
    j = int(np.argmax(below))
    if j == 0:
        return float(eps[0])
    x0, x1 = eps[j - 1], eps[j]
    y0, y1 = retention_row[j - 1], retention_row[j]
    if y1 == y0:
        return float(x1)
    return float(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0))


def nearest_idx(eps, target):
    return int(np.argmin(np.abs(eps - target)))


def analyze(label, path, metric, min_r0=1e-6):
    eps, arr, tm_names = load_method(path, metric)
    tm_mean = per_teammate_mean(arr)                       # (num_tm, E)
    # Safety net: drop teammates that are collapsed at eps=0 (R(0)~=0); their
    # retention is undefined and would distort the population aggregate.
    keep = tm_mean[:, 0] > min_r0
    if not keep.all():
        dropped = [tm_names[i] for i in range(len(tm_names)) if not keep[i]]
        print(f"[{label}] dropping {len(dropped)} collapsed teammate(s) with "
              f"R(0)<={min_r0}: {dropped}", flush=True)
        tm_mean = tm_mean[keep]
        tm_names = [tm_names[i] for i in range(len(tm_names)) if keep[i]]
    r0 = tm_mean[:, [0]]                                   # (num_tm,1) return at eps=0
    retention = np.divide(tm_mean, r0, out=np.zeros_like(tm_mean), where=r0 != 0)
    retention = np.clip(retention, 0.0, None)

    ret_pt, ret_lo, ret_hi = ci_over_teammates(retention)  # population retention curve
    abs_pt, abs_lo, abs_hi = ci_over_teammates(tm_mean)     # population absolute curve

    # Per-teammate fragility scalars. The "low" probe must be the smallest NONZERO
    # epsilon on the grid -- snapping to eps=0 would make retention trivially 1.0 and
    # silently disable the cliff test (e.g. on a 0,0.1,...,1.0 grid where 0.05 is absent).
    nz = np.flatnonzero(eps > 0)
    i05 = int(nz[0]) if nz.size else 0
    i10 = nearest_idx(eps, 0.20) if eps.max() >= 0.2 else i05
    ret05 = retention[:, i05]
    ret10 = retention[:, i10]
    ehalf = np.array([eps_half(eps, retention[i]) for i in range(retention.shape[0])])

    return {
        "label": label, "eps": eps, "tm_names": tm_names,
        "tm_mean": tm_mean, "retention": retention,
        "ret_pt": ret_pt, "ret_lo": ret_lo, "ret_hi": ret_hi,
        "abs_pt": abs_pt, "abs_lo": abs_lo, "abs_hi": abs_hi,
        "i05": i05, "i10": i10, "ret05": ret05, "ret10": ret10, "ehalf": ehalf,
    }


def fmt_ci(pt, lo, hi):
    return f"{pt:.2f} [{lo:.2f}, {hi:.2f}]"


def build_report(results, metric):
    L = []
    L.append(f"# Epsilon-perturbation robustness (handshake test) — metric `{metric}`\n")
    L.append("Each teammate is paired with its own co-trained BR; the BR emits a uniform-random\n"
             "available action with probability epsilon. Return collapse at small epsilon = a\n"
             "fine-grained handshake; graceful decay = robust cooperation. CIs are 95% bootstrap\n"
             "over teammates.\n")

    for r in results:
        eps = r["eps"]
        L.append(f"\n## {r['label']}  (n={len(r['tm_names'])} teammates)\n")
        L.append("| epsilon | mean return [95% CI] | mean retention R(eps)/R(0) [95% CI] |")
        L.append("|---|---|---|")
        for k in range(len(eps)):
            L.append(f"| {eps[k]:g} | {fmt_ci(r['abs_pt'][k], r['abs_lo'][k], r['abs_hi'][k])} "
                     f"| {fmt_ci(r['ret_pt'][k], r['ret_lo'][k], r['ret_hi'][k])} |")
        e05 = eps[r["i05"]]; e10 = eps[r["i10"]]
        n_frag10 = int((r["ret10"] < 0.7).sum())
        n_cliff = int((r["ret05"] < 0.5).sum())
        L.append(f"\n**Fragility summary:** mean retention @eps={e05:g} = {r['ret05'].mean():.3f}, "
                 f"@eps={e10:g} = {r['ret10'].mean():.3f}; "
                 f"median eps_half = {np.nanmedian(r['ehalf']):.3f}. "
                 f"Teammates with retention@{e10:g} < 0.70: **{n_frag10}/{len(r['tm_names'])}**; "
                 f"with retention@{e05:g} < 0.50 (sharp cliff): **{n_cliff}/{len(r['tm_names'])}**.")

    # per-teammate appendix (retention at low eps + eps_half)
    for r in results:
        eps = r["eps"]; e05 = eps[r["i05"]]; e10 = eps[r["i10"]]
        L.append(f"\n### Per-teammate — {r['label']}\n")
        L.append(f"| teammate | R(0) | retention@{e05:g} | retention@{e10:g} | eps_half |")
        L.append("|---|---|---|---|---|")
        order = np.argsort(r["ret10"])  # most fragile first
        for i in order:
            L.append(f"| {r['tm_names'][i]} | {r['tm_mean'][i,0]:.1f} | "
                     f"{r['ret05'][i]:.3f} | {r['ret10'][i]:.3f} | "
                     f"{r['ehalf'][i]:.3f} |")
    return "\n".join(L) + "\n"


def make_plot(results, metric, out_plot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in results:
        eps = r["eps"]
        axes[0].plot(eps, r["abs_pt"], marker="o", label=r["label"])
        axes[0].fill_between(eps, r["abs_lo"], r["abs_hi"], alpha=0.15)
        axes[1].plot(eps, r["ret_pt"], marker="o", label=r["label"])
        axes[1].fill_between(eps, r["ret_lo"], r["ret_hi"], alpha=0.15)
    axes[0].set_xlabel("epsilon (BR random-action prob)"); axes[0].set_ylabel(f"mean {metric}")
    axes[0].set_title("Absolute team return"); axes[0].legend()
    axes[1].set_xlabel("epsilon (BR random-action prob)"); axes[1].set_ylabel("retention R(eps)/R(0)")
    axes[1].set_title("Normalized retention"); axes[1].axhline(0.5, ls="--", c="gray", lw=0.8)
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_plot) or ".", exist_ok=True)
    fig.savefig(out_plot, bbox_inches="tight")
    print(f"Saved plot {out_plot}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True,
                    help="label=path.npz entries, one per method")
    ap.add_argument("--metric", default="base_return")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-plot", default=None)
    args = ap.parse_args()

    results = []
    for spec in args.npz:
        label, path = spec.split("=", 1)
        results.append(analyze(label, path, args.metric))

    report = build_report(results, args.metric)
    os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write(report)
    print(report)
    print(f"Saved report {args.out_md}", flush=True)

    if args.out_plot:
        make_plot(results, args.metric, args.out_plot)


if __name__ == "__main__":
    main()
