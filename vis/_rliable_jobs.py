"""Bootstrap jobs run in a spawned worker pool. Imports numpy/rliable only: the
workers must not pull in JAX (vis.plot_globals does), which is why this is a
separate module from vis/rliable_plots.py."""
import numpy as np
from rliable import library as rly, metrics


def poi_job(job):
    key, a, b, reps = job
    pt, ci = rly.get_interval_estimates(
        {"p": (a, b)}, func=lambda x, y: np.array([metrics.probability_of_improvement(x, y)]),
        reps=reps)
    return key, float(pt["p"][0]), float(ci["p"][0, 0]), float(ci["p"][1, 0])


def stat_job(job):
    """Median / IQM / Mean of one (method, task) matrix."""
    key, arr, reps = job
    fns = lambda x: np.array([metrics.aggregate_median(x), metrics.aggregate_iqm(x),
                              metrics.aggregate_mean(x)])
    pt, ci = rly.get_interval_estimates({"m": arr}, func=fns, reps=reps)
    return key, pt["m"].tolist(), ci["m"].tolist()
