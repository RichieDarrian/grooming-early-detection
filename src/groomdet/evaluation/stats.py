"""Validation procedures for the predictive layer.

* bootstrap 95% confidence intervals (1,000 resamples)
* McNemar test on recall between two models (paired, on the true positives)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from .metrics import METRICS


def weighted_metrics(y, pred, score, w) -> dict[str, np.ndarray]:
    """All metrics of ``compute_metrics`` for many weightings of the same items at once.

    ``w`` has shape (k, n), and row j gives how often each item appears in resample j.
    With integer weights this equals running ``compute_metrics`` on the resampled
    rows (ties in the score are grouped the same way as in scikit-learn)."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    score = np.asarray(score, dtype=float)
    w = np.asarray(w, dtype=float)
    # Threshold metrics from the weighted confusion counts
    tp = (w * (y & pred)).sum(1)
    fp = (w * (~y & pred)).sum(1)
    fn = (w * (y & ~pred)).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        f05 = np.where(precision + recall > 0, 1.25 * precision * recall / (0.25 * precision + recall), 0.0)

    # Ranking metrics from the cumulative TP and FP counts at every distinct score, highest first
    by_score = np.argsort(-score, kind="mergesort")
    sorted_score = score[by_score]
    tie_ends = np.r_[np.flatnonzero(np.diff(sorted_score) != 0), len(sorted_score) - 1]  # last item per tie
    cum_tp = np.cumsum(w[:, by_score] * y[by_score], axis=1)[:, tie_ends]
    cum_fp = np.cumsum(w[:, by_score] * ~y[by_score], axis=1)[:, tie_ends]
    n_pos, n_neg = cum_tp[:, -1:], cum_fp[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision_curve = np.nan_to_num(cum_tp / (cum_tp + cum_fp))
        recall_curve = cum_tp / n_pos
        recall_steps = np.diff(np.c_[np.zeros(len(w)), recall_curve], axis=1)
        average_precision = (recall_steps * precision_curve).sum(1)  # same step rule as scikit-learn
        tpr = np.c_[np.zeros(len(w)), cum_tp / n_pos]
        fpr = np.c_[np.zeros(len(w)), cum_fp / n_neg]
        roc_auc = np.trapezoid(tpr, fpr, axis=1)
    return {"precision": precision,
            "recall": recall,
            "f1": f1,
            "f0.5": f05,
            "roc_auc": roc_auc,
            "pr_auc": average_precision}


def bootstrap_ci(y, pred, score, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0, chunk: int = 20) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for every metric. Resamples are stratified by
    class, so each resample keeps the original number of positives. The
    resamples are drawn as count vectors and evaluated together, which gives
    the same result as resampling rows but is much faster on large test sets."""
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = {metric: [] for metric in METRICS}
    n_done = 0
    while n_done < n_boot:  # chunks of 20 resamples keep the (resamples x items) weight matrix small
        n_chunk = min(chunk, n_boot - n_done)
        counts = np.zeros((n_chunk, len(y)))
        counts[:, pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=n_chunk)
        counts[:, neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=n_chunk)
        chunk_metrics = weighted_metrics(y, pred, score, counts)
        for metric in METRICS:
            draws[metric].append(chunk_metrics[metric])
        n_done += n_chunk
    lower, upper = 100 * alpha / 2, 100 * (1 - alpha / 2)
    ci = {}
    for metric in METRICS:
        values = np.concatenate(draws[metric])
        ci[metric] = (float(np.nanpercentile(values, lower)), float(np.nanpercentile(values, upper)))
    return ci


def mcnemar_recall(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare the recall of two models on the same test conversations.

    Only true grooming conversations are used. b01 = found by A but not B,
    b10 = found by B but not A. The exact binomial test is used when
    b01 + b10 < 25, otherwise the chi-square test with continuity correction.
    """
    paired = a[["conv_id", "y", "pred"]].merge(b[["conv_id", "pred"]], on="conv_id", suffixes=("_a", "_b"))
    grooming = paired[paired.y == 1]
    a_only = int(((grooming.pred_a == 1) & (grooming.pred_b == 0)).sum())
    b_only = int(((grooming.pred_a == 0) & (grooming.pred_b == 1)).sum())
    n_discordant = a_only + b_only
    if n_discordant == 0:
        p_value, statistic, test = 1.0, 0.0, "none"
    elif n_discordant < 25:
        p_value = float(binomtest(min(a_only, b_only), n_discordant, 0.5).pvalue)
        statistic, test = float("nan"), "exact"
    else:
        statistic = (abs(a_only - b_only) - 1) ** 2 / n_discordant
        p_value, test = float(chi2.sf(statistic, 1)), "chi2_cc"
    return {"positives": int(len(grooming)),
            "recall_a": float((grooming.pred_a == 1).mean()) if len(grooming) else np.nan,
            "recall_b": float((grooming.pred_b == 1).mean()) if len(grooming) else np.nan,
            "a_only": a_only,
            "b_only": b_only,
            "statistic": statistic,
            "p_value": p_value,
            "test": test}
