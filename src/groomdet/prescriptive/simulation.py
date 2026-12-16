"""Monte Carlo simulation of review batches (Section 3.10).

For one scenario (capacity fraction beta, prevalence pi, overhead kappa, noise
sigma) R batches of n conversations are drawn with replacement from the test
set, with n*pi grooming and n*(1-pi) non-grooming conversations. All policies
see the same batch, so their results are paired.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import EPS, adjust_prevalence
from .policies import POLICIES, oracle


def batch_metrics(x, y, cost) -> dict[str, float]:
    """Outcome of one selection x on one batch (Recall@B and Precision@B of Section 3.11)."""
    tp = int((x & y).sum())
    n_selected = int(x.sum())
    words = float(cost[x].sum())
    return {"tp": tp, "selected": n_selected, "recall_b": tp / max(1, int(y.sum())),
            "precision_b": tp / n_selected if n_selected else 0.0, "words_per_tp": words / tp if tp else np.nan,
            "words": words}


def run_scenario(pool: pd.DataFrame, pi0: float, beta: float, pi: float, kappa: float = 0.0,
                 sigma: float = 0.0, reps: int = 1000, n: int = 1000, seed: int = 0,
                 policies: dict | None = None) -> pd.DataFrame:
    """``pool`` holds the test conversations with columns y, p (calibrated) and w (prefix words).

    Batches depend only on (seed, pi, replication), so the same conversations are
    drawn for every model, capacity, overhead and noise level (common random numbers)."""
    policies = policies or POLICIES
    y_all = pool.y.to_numpy().astype(bool)
    p_all = pool.p.to_numpy(dtype=float)
    w_all = pool.w.to_numpy(dtype=float)
    grooming, other = np.flatnonzero(y_all), np.flatnonzero(~y_all)
    n_grooming = max(1, int(round(n * pi)))
    pi_key = int(round(pi * 1e4))  # integer form of pi for the random seed
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng([seed, pi_key, rep])
        # Drawn with replacement, then shuffled so the batch order says nothing about the label
        batch = rng.permutation(np.concatenate([rng.choice(grooming, n_grooming),
                                                rng.choice(other, n - n_grooming)]))
        y, w = y_all[batch], w_all[batch]
        p = adjust_prevalence(p_all[batch], pi0, pi)
        if sigma > 0:  # score noise, Gaussian noise with sd sigma on the logit
            noise_rng = np.random.default_rng([seed, pi_key, rep, 7])
            clipped = np.clip(p, EPS, 1 - EPS)
            logit = np.log(clipped / (1 - clipped))
            p = 1 / (1 + np.exp(-(logit + sigma * noise_rng.standard_normal(len(clipped)))))
        cost = kappa + w  # fixed overhead per conversation plus its prefix words
        budget = beta * cost.sum()
        x_oracle = oracle(y, cost, budget)
        tp_oracle = int((x_oracle & y).sum())
        scenario = {"rep": rep, "beta": beta, "pi": pi, "kappa": kappa, "sigma": sigma}
        for name, policy in [*policies.items(), ("oracle", None)]:
            x = x_oracle if name == "oracle" else policy(p, cost, budget, rng=np.random.default_rng([seed, rep, 99]))
            outcome = batch_metrics(x, y, cost)
            outcome["expected_tp"] = float(p[x].sum())
            outcome["regret"] = (tp_oracle - outcome["tp"]) / tp_oracle if tp_oracle else 0.0
            rows.append({**scenario, "policy": name, **outcome})
    return pd.DataFrame(rows)


def cvar(values, alpha: float = 0.10) -> float:
    """Mean of the worst alpha share of outcomes (Equation 2.20), larger is better."""
    ascending = np.sort(np.asarray(values, dtype=float))
    n_worst = max(1, int(np.ceil(alpha * len(ascending))))
    return float(ascending[:n_worst].mean())
