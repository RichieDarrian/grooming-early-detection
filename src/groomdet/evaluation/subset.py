"""Fair comparison with M4, with every model scored on the same test conversations as M4."""

from __future__ import annotations

import pandas as pd

from .metrics import METRICS, compute_metrics


def subset_table(predictions: pd.DataFrame, reference: str = "m4") -> pd.DataFrame:
    """In-domain, full-regime metrics of all models on the conversations ``reference`` was tested on,
    as mean and standard deviation over seeds."""
    in_domain_full = predictions[(predictions.train_dataset == predictions.dataset) & (predictions.regime == "full")]
    rows = []
    for dataset, dataset_preds in in_domain_full.groupby("dataset"):
        reference_preds = dataset_preds[dataset_preds.model == reference]
        if reference_preds.empty:
            continue
        for rho, rho_preds in dataset_preds.groupby("rho"):
            reference_ids = set(reference_preds[reference_preds.rho == rho].conv_id)
            for (model, seed), run in rho_preds[rho_preds.conv_id.isin(reference_ids)].groupby(["model", "seed"]):
                rows.append({"dataset": dataset, "rho": rho, "model": model, "seed": seed,
                             **compute_metrics(run.y, run.pred, run.score)})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["dataset", "model", "rho"]).agg(
        n_seeds=("seed", "nunique"), n=("n", "first"), positives=("positives", "first"),
        **{f"{metric}_mean": (metric, "mean") for metric in METRICS},
        **{f"{metric}_sd": (metric, "std") for metric in METRICS}).reset_index()
