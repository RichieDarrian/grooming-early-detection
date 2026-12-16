"""Predictive metrics, namely precision, recall, F1, F0.5, ROC-AUC, and PR-AUC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)

METRICS = ["precision", "recall", "f1", "f0.5", "roc_auc", "pr_auc"]


def compute_metrics(y, pred, score) -> dict[str, float]:
    """Threshold metrics from ``pred`` (the model's own decision), ranking metrics from ``score``."""
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score, dtype=float)
    both_classes = y.min() != y.max() if len(y) else False  # the AUCs are undefined with one class
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(fbeta_score(y, pred, beta=1.0, zero_division=0)),
        "f0.5": float(fbeta_score(y, pred, beta=0.5, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, score)) if both_classes else float("nan"),
    }
