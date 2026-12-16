"""Common interface for all predictive models.

``fit`` trains on prefixes of proportion ``rho_train`` of the training
conversations and tunes hyperparameters on the validation conversations
(same ``rho_train``) with PR-AUC as the selection criterion.
``predict`` returns (score, pred) for prefixes of proportion ``rho``, where a
higher score means more likely predatory and ``pred`` is the model's own
0/1 decision (SVM sign, or probability >= 0.5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from ..data.schema import Conversation


def pr_auc(y, score) -> float:
    """Average precision, the selection criterion on validation (NaN when only one class)."""
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, score))


class BaseModel(ABC):
    name: str = "base"

    def __init__(self, cfg: dict[str, Any], seed: int = 42, workdir: str | None = None):
        self.cfg = cfg
        self.seed = seed
        self.workdir = workdir          # where checkpoints / caches for this run live
        self.selected: dict[str, Any] = {}  # hyperparameters chosen on validation

    @abstractmethod
    def fit(self, train: list[Conversation], val: list[Conversation], rho_train: float) -> None:
        ...

    @abstractmethod
    def predict(self, convs: list[Conversation], rho: float) -> tuple[np.ndarray, np.ndarray]:
        ...
