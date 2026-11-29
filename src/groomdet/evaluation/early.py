"""Early-detection analysis.

For every model the F1 ratio F1(rho) / F1(100%) is computed. The earliest
acceptable prefix rho* is the smallest rho < 1 whose ratio is at least 0.9.
A model meets the early-detection criterion when such a rho* exists and F1
does not decrease as rho grows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def early_detection_table(summary: pd.DataFrame, threshold: float = 0.9,
                          metric: str = "f1_mean") -> pd.DataFrame:
    """``summary`` has one row per (group..., rho) with a mean F1 over seeds."""
    keys = [c for c in ("train_dataset", "dataset", "model", "regime") if c in summary.columns]
    rows = []
    for gkey, g in summary.groupby(keys):
        g = g.sort_values("rho")
        full = g.loc[np.isclose(g.rho, 1.0), metric]
        f1_full = float(full.iloc[0]) if len(full) else np.nan
        ratios = g[metric] / f1_full if f1_full and not np.isnan(f1_full) else g[metric] * np.nan
        early = g[(g.rho < 1.0) & (ratios >= threshold)]
        rho_star = float(early.rho.min()) if len(early) else np.nan
        f1_seq = g[metric].to_numpy()
        row = dict(zip(keys, gkey if isinstance(gkey, tuple) else (gkey,)))
        row.update({f"f1_rho{int(round(r * 100))}": v for r, v in zip(g.rho, g[metric])})
        row.update({f"ratio_rho{int(round(r * 100))}": v for r, v in zip(g.rho, ratios)})
        row.update({
            "f1_full": f1_full,
            "rho_star": rho_star,
            "non_decreasing": bool(np.all(np.diff(f1_seq) >= -1e-9)),
            "meets_criterion": bool(not np.isnan(rho_star) and np.all(np.diff(f1_seq) >= -1e-9)),
        })
        rows.append(row)
    return pd.DataFrame(rows)
