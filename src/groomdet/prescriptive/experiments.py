"""Running scenarios in parallel and summarizing the paired policy comparisons."""

from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..utils import get_logger
from .simulation import cvar, run_scenario

log = get_logger("prescriptive")
SCEN = ["dataset", "model", "rho", "beta", "pi", "kappa", "sigma"]  # columns that identify a scenario


def _job(job):
    """One scenario. ``job`` = (dataset, model, rho, model_seed, pool, pi0, beta, pi, kappa, sigma,
    reps, n, simulation_seed, policies), a tuple so it can be sent to a worker process."""
    dataset, model, rho, model_seed, pool, pi0, beta, pi, kappa, sigma, reps, n, simulation_seed, policies = job
    batches = run_scenario(pool, pi0, beta=beta, pi=pi, kappa=kappa, sigma=sigma, reps=reps, n=n,
                           seed=simulation_seed, policies=policies)
    batches.insert(0, "model_seed", model_seed)
    batches.insert(0, "rho", rho)
    batches.insert(0, "model", model)
    batches.insert(0, "dataset", dataset)
    return batches


def run_jobs(jobs, workers):
    """Run the scenarios on ``workers`` processes. Every scenario seeds itself, so the order
    in which they finish does not change the results."""
    start = time.time()
    results = []
    with Pool(workers) as pool:
        for n_done, batches in enumerate(pool.imap_unordered(_job, jobs), 1):
            results.append(batches)
            if n_done % 10 == 0 or n_done == len(jobs):
                log.info("%d/%d scenarios done (%.1f min)", n_done, len(jobs), (time.time() - start) / 60)
    return pd.concat(results, ignore_index=True)


def summarize(raw: pd.DataFrame, keys=SCEN) -> pd.DataFrame:
    """Mean TP with a normal 95% CI, CVaR at 10%, and the mean of the other batch metrics
    per scenario and policy."""
    rows = []
    for key, batches in raw.groupby(keys + ["policy"]):
        tp = batches.tp.to_numpy(dtype=float)
        se = tp.std(ddof=1) / np.sqrt(len(tp)) if len(tp) > 1 else np.nan
        rows.append({**dict(zip(keys + ["policy"], key)), "reps": len(batches),
                     "tp_mean": tp.mean(), "tp_lo": tp.mean() - 1.96 * se, "tp_hi": tp.mean() + 1.96 * se,
                     "tp_cvar10": cvar(tp, 0.10), "recall_b": batches.recall_b.mean(),
                     "precision_b": batches.precision_b.mean(), "words_per_tp": batches.words_per_tp.mean(),
                     "regret": batches.regret.mean(), "selected": batches.selected.mean()})
    return pd.DataFrame(rows)


def compare(raw: pd.DataFrame, keys=SCEN, a="knapsack", b="risk_only") -> pd.DataFrame:
    """Paired comparison of policy a with policy b per scenario, with the TP gain per batch, its 95% CI,
    the share of batches won, tied and lost, and the Wilcoxon signed-rank test."""
    rows = []
    for key, batches in raw.groupby(keys):
        tp = batches.pivot(index="rep", columns="policy", values="tp")  # one row per batch, paired
        gain = (tp[a] - tp[b]).to_numpy(dtype=float)
        if np.all(gain == 0):
            statistic, p_value = np.nan, 1.0  # the test is undefined when every pair ties
        else:
            # zero_method="wilcox" drops tied batches, the usual form of the test
            test = wilcoxon(tp[a], tp[b], zero_method="wilcox", alternative="two-sided")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        se = gain.std(ddof=1) / np.sqrt(len(gain))
        rows.append({**dict(zip(keys, key)), "reps": len(gain), f"tp_{a}": tp[a].mean(), f"tp_{b}": tp[b].mean(),
                     "gain_mean": gain.mean(), "gain_lo": gain.mean() - 1.96 * se, "gain_hi": gain.mean() + 1.96 * se,
                     "rel_gain": tp[a].mean() / tp[b].mean() - 1 if tp[b].mean() > 0 else np.nan,
                     "gain_cvar10": cvar(gain, 0.10), "win": float((gain > 0).mean()),
                     "tie": float((gain == 0).mean()), "loss": float((gain < 0).mean()),
                     "wilcoxon_stat": statistic, "p_value": p_value})
    return pd.DataFrame(rows)
