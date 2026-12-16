"""Shared helpers for the prescriptive scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def rho_star(root: Path, dataset: str, model: str, default: float = 0.3) -> float:
    """Earliest acceptable prefix of a model (full regime) from the evaluation step."""
    path = root / "tables" / "predictive" / "early_detection.csv"
    if path.exists():
        early = pd.read_csv(path)
        row = early[(early.dataset == dataset) & (early.train_dataset == dataset) & (early.model == model)
                    & (early.regime == "full")]
        if len(row) and not np.isnan(row.rho_star.iloc[0]):
            return float(row.rho_star.iloc[0])
    return default  # no acceptable early prefix, so fall back to 30%


def load_pool(root: Path, dataset: str, model: str, rho: float, seed: int | None = None):
    """Calibrated test predictions of one run as (pool with y, p, w, validation prevalence, seed)."""
    prefix = f"{dataset}__{model}__full__rho{int(round(rho * 100)):03d}__seed"
    files = sorted((root / "calibrated").glob(prefix + "*.parquet"), key=lambda f: int(f.stem.split("seed")[-1]))
    if seed is not None:
        files = [f for f in files if f.stem.endswith(f"seed{seed}")]
    if not files:
        raise FileNotFoundError(f"no calibrated predictions for {prefix}*, run scripts/06_calibrate.py first")
    file = files[0]  # smallest seed by default
    calibration_info = json.loads(file.with_suffix(".json").read_text())
    return pd.read_parquet(file), float(calibration_info["pi_val"]), int(file.stem.split("seed")[-1])
