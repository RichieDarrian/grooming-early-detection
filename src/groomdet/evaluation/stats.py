"""Validation procedures of Table 3.5 for the predictive layer.

* bootstrap 95% confidence intervals (1,000 resamples)
* McNemar test on recall between two models (paired, on the true positives)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from .metrics import METRICS, compute_metrics


def bootstrap_ci(y, pred, score, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for every metric. Resamples are stratified by
    class, so each resample keeps the original number of positives."""
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = {m: [] for m in METRICS}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = compute_metrics(y[idx], pred[idx], score[idx])
        for k in METRICS:
            draws[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))) for k, v in draws.items()}


def mcnemar_recall(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare the recall of two models on the same test conversations.

    Only true grooming conversations are used. b01 = found by A but not B,
    b10 = found by B but not A. The exact binomial test is used when
    b01 + b10 < 25, otherwise the chi-square test with continuity correction.
    """
    m = a[["conv_id", "y", "pred"]].merge(b[["conv_id", "pred"]], on="conv_id", suffixes=("_a", "_b"))
    m = m[m.y == 1]
    a_only = int(((m.pred_a == 1) & (m.pred_b == 0)).sum())
    b_only = int(((m.pred_a == 0) & (m.pred_b == 1)).sum())
    n = a_only + b_only
    if n == 0:
        p, stat, test = 1.0, 0.0, "none"
    elif n < 25:
        p, stat, test = float(binomtest(min(a_only, b_only), n, 0.5).pvalue), float("nan"), "exact"
    else:
        stat = (abs(a_only - b_only) - 1) ** 2 / n
        p, test = float(chi2.sf(stat, 1)), "chi2_cc"
    return {"positives": int(len(m)), "recall_a": float((m.pred_a == 1).mean()) if len(m) else np.nan,
            "recall_b": float((m.pred_b == 1).mean()) if len(m) else np.nan,
            "a_only": a_only, "b_only": b_only, "statistic": stat, "p_value": p, "test": test}
