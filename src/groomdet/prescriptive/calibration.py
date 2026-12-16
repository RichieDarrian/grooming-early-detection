"""Probability calibration (Platt scaling and isotonic regression).

The calibrator is fitted on the validation predictions of a run and applied to
its test predictions. The method with the lower Brier score in 5-fold
cross-validation on the validation set is kept, so the test set is never used
to choose it.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6  # keeps probabilities away from 0 and 1, where the logit is infinite


def _platt_input(score: np.ndarray) -> np.ndarray:
    """Platt scaling is linear in its input. An SVM margin is used as it is, a probability
    (B0, M3) is turned into its logit first."""
    score = np.asarray(score, dtype=float)
    if score.min() >= 0.0 and score.max() <= 1.0:
        prob = np.clip(score, EPS, 1 - EPS)
        return np.log(prob / (1 - prob))
    return score


class Platt:
    name = "platt"

    def fit(self, score, y):
        # C=1e6 switches off the L2 penalty of scikit-learn, because Platt scaling is a plain logistic fit
        self.logistic = LogisticRegression(C=1e6, max_iter=1000).fit(_platt_input(score).reshape(-1, 1), y)
        return self

    def predict(self, score):
        return self.logistic.predict_proba(_platt_input(score).reshape(-1, 1))[:, 1]


class Isotonic:
    name = "isotonic"

    def fit(self, score, y):
        # Clipped to [0, 1], and test scores outside the validation range get the nearest value
        self.isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(score, y)
        return self

    def predict(self, score):
        return self.isotonic.predict(score)


METHODS = {"platt": Platt, "isotonic": Isotonic}


def brier(p, y) -> float:
    """Mean squared difference between probability and outcome (Equation 2.10)."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins (Equation 2.11)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    bin_of = np.minimum((p * bins).astype(int), bins - 1)  # p = 1.0 goes into the last bin
    error = 0.0
    for b in range(bins):
        in_bin = bin_of == b
        if in_bin.any():
            error += in_bin.mean() * abs(y[in_bin].mean() - p[in_bin].mean())
    return float(error)


def reliability_curve(p, y, bins: int = 10):
    """Mean predicted probability, observed positive rate, and count per bin."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    bin_of = np.minimum((p * bins).astype(int), bins - 1)
    rows = [(p[bin_of == b].mean(), y[bin_of == b].mean(), int((bin_of == b).sum()))
            for b in range(bins) if (bin_of == b).any()]
    return np.array(rows) if rows else np.zeros((0, 3))


def cv_brier(method: str, score, y, folds: int = 5, seed: int = 0) -> float:
    """Brier score of out-of-fold calibrated probabilities on the validation set.
    Fewer folds when a class has fewer than ``folds`` members, so every fold has both classes."""
    score, y = np.asarray(score, dtype=float), np.asarray(y)
    n_folds = min(folds, int(y.sum()), int((1 - y).sum()))
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out_of_fold = np.zeros(len(y))
    for fit_rows, held_out in kfold.split(score.reshape(-1, 1), y):
        out_of_fold[held_out] = METHODS[method]().fit(score[fit_rows], y[fit_rows]).predict(score[held_out])
    return brier(out_of_fold, y)


def choose_and_fit(score_val, y_val, seed: int = 0):
    """Return (chosen method name, fitted calibrator, cross-validated Brier per method)."""
    cv_brier_of = {method: cv_brier(method, score_val, y_val, seed=seed) for method in METHODS}
    best = min(cv_brier_of, key=cv_brier_of.get)
    return best, METHODS[best]().fit(np.asarray(score_val, dtype=float), np.asarray(y_val)), cv_brier_of


def adjust_prevalence(p, pi_old: float, pi_new: float) -> np.ndarray:
    """Bayes adjustment of calibrated probabilities to a new prevalence (Equation 2.12)."""
    p = np.asarray(p, dtype=float)
    grooming_part = (pi_new / pi_old) * p
    other_part = ((1 - pi_new) / (1 - pi_old)) * (1 - p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(grooming_part + other_part > 0, grooming_part / (grooming_part + other_part), 0.0)
