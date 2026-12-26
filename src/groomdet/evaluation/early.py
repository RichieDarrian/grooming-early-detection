"""Early-detection analysis.

For every model the F1 ratio F1(rho) / F1(100%) is computed. The earliest
acceptable prefix rho* is the smallest rho < 1 whose ratio is at least 0.9.
A model meets the early-detection criterion when such a rho* exists and F1
does not decrease as rho grows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def early_detection_table(summary: pd.DataFrame, threshold: float = 0.9, metric: str = "f1_mean") -> pd.DataFrame:
    """``summary`` has one row per (group..., rho) with a mean F1 over seeds."""
    keys = [col for col in ("train_dataset", "dataset", "model", "regime") if col in summary.columns]
    rows = []
    for key, group in summary.groupby(keys):
        group = group.sort_values("rho")
        full = group.loc[np.isclose(group.rho, 1.0), metric]
        f1_full = float(full.iloc[0]) if len(full) else np.nan
        ratios = group[metric] / f1_full if f1_full and not np.isnan(f1_full) else group[metric] * np.nan
        early = group[(group.rho < 1.0) & (ratios >= threshold)]
        rho_star = float(early.rho.min()) if len(early) else np.nan
        non_decreasing = bool(np.all(np.diff(group[metric].to_numpy()) >= -1e-9))  # tolerance for float noise
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row.update({f"f1_rho{int(round(rho * 100))}": f1 for rho, f1 in zip(group.rho, group[metric])})
        row.update({f"ratio_rho{int(round(rho * 100))}": ratio for rho, ratio in zip(group.rho, ratios)})
        row.update({"f1_full": f1_full,
                    "rho_star": rho_star,
                    "non_decreasing": non_decreasing,
                    "meets_criterion": bool(not np.isnan(rho_star) and non_decreasing)})
        rows.append(row)
    return pd.DataFrame(rows)
