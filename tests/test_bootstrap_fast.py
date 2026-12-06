import numpy as np

from groomdet.evaluation.metrics import METRICS, compute_metrics
from groomdet.evaluation.stats import bootstrap_ci, weighted_metrics


def test_weighted_metrics_equal_resampled_rows():
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.2).astype(int)
    score = np.round(rng.random(n) + 0.5 * y, 2)          # rounded, so there are ties
    pred = (score > 0.7).astype(int)
    for _ in range(5):
        idx = rng.integers(0, n, n)
        w = np.bincount(idx, minlength=n)[None, :]
        fast = weighted_metrics(y, pred, score, w)
        slow = compute_metrics(y[idx], pred[idx], score[idx])
        for m in METRICS:
            assert abs(fast[m][0] - slow[m]) < 1e-9, m


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(int)
    score = rng.random(500) + y
    pred = (score > 1.0).astype(int)
    ci = bootstrap_ci(y, pred, score, n_boot=200, seed=0)
    point = compute_metrics(y, pred, score)
    for m in METRICS:
        lo, hi = ci[m]
        assert lo <= point[m] + 1e-9 and point[m] - 1e-9 <= hi, m
