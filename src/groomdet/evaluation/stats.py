"""Validation procedures for the predictive layer.

* bootstrap 95% confidence intervals (1,000 resamples)
* McNemar test on recall between two models (paired, on the true positives)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from .metrics import METRICS, compute_metrics


def weighted_metrics(y, pred, score, w) -> dict[str, np.ndarray]:
    """All metrics of ``compute_metrics`` for many weightings of the same items at once.

    ``w`` has shape (k, n): row j gives how often each item appears in resample j.
    With integer weights this equals running ``compute_metrics`` on the resampled
    rows (ties in the score are grouped the same way as in scikit-learn)."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    score = np.asarray(score, dtype=float)
    w = np.asarray(w, dtype=float)
    tp = (w * (y & pred)).sum(1)
    fp = (w * (~y & pred)).sum(1)
    fn = (w * (y & ~pred)).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
        f05 = np.where(prec + rec > 0, 1.25 * prec * rec / (0.25 * prec + rec), 0.0)
    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    ends = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]   # last item of each tie group
    wy = w[:, order] * y[order]
    wn = w[:, order] * ~y[order]
    tps = np.cumsum(wy, axis=1)[:, ends]
    fps = np.cumsum(wn, axis=1)[:, ends]
    P, N = tps[:, -1:], fps[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision_curve = np.nan_to_num(tps / (tps + fps))
        recall_curve = tps / P
        d_rec = np.diff(np.c_[np.zeros(len(w)), recall_curve], axis=1)
        ap = (d_rec * precision_curve).sum(1)
        tpr = np.c_[np.zeros(len(w)), tps / P]
        fpr = np.c_[np.zeros(len(w)), fps / N]
        auc = np.trapezoid(tpr, fpr, axis=1)
    return {"precision": prec, "recall": rec, "f1": f1, "f0.5": f05, "roc_auc": auc, "pr_auc": ap}


def bootstrap_ci(y, pred, score, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0, chunk: int = 20) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for every metric. Resamples are stratified by
    class, so each resample keeps the original number of positives. The
    resamples are drawn as count vectors and evaluated together, which gives
    the same result as resampling rows but is much faster on large test sets."""
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = {m: [] for m in METRICS}
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        w = np.zeros((k, len(y)))
        w[:, pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=k)
        w[:, neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=k)
        res = weighted_metrics(y, pred, score, w)
        for m in METRICS:
            draws[m].append(res[m])
        done += k
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {}
    for m in METRICS:
        v = np.concatenate(draws[m])
        out[m] = (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi)))
    return out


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
