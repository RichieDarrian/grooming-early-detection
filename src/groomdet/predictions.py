"""Standard prediction files, the contract between the predictive layer and
everything after it (calibration, knapsack, simulation, statistical tests).

Every model writes one parquet file per run with the same columns, so later
steps never need to know which model produced the scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data.schema import Conversation, conversation_words, participants
from .prefix import prefix_messages

COLUMNS = ["conv_id", "dataset", "train_dataset", "split", "y", "score", "pred", "model", "regime", "rho", "rho_train", "seed", "w_rho", "n_messages_prefix", "n_participants_full"]


def run_name(model: str, train_dataset: str, test_dataset: str, regime: str, rho: float, seed: int) -> str:
    """e.g. "pjzc-to-pan12__m2__full__rho030__seed0". Also the prediction file name."""
    data = train_dataset if train_dataset == test_dataset else f"{train_dataset}-to-{test_dataset}"
    return f"{data}__{model}__{regime}__rho{int(round(rho * 100)):03d}__seed{seed}"


def build_frame(convs: list[Conversation], rho: float, score: np.ndarray, pred: np.ndarray, *, model: str, train_dataset: str, regime: str, rho_train: float, seed: int) -> pd.DataFrame:
    """One row per conversation with the label, the model output at prefix rho, and the prefix review cost."""
    rows = []
    for conv, conv_score, conv_pred in zip(convs, score, pred):
        prefix = prefix_messages(conv, rho)
        rows.append({"conv_id": conv.conv_id,
                     "dataset": conv.dataset,
                     "train_dataset": train_dataset,
                     "split": conv.split,
                     "y": int(conv.label),
                     "score": float(conv_score),
                     "pred": int(conv_pred),
                     "model": model,
                     "regime": regime,
                     "rho": float(rho),
                     "rho_train": float(rho_train),
                     "seed": int(seed),
                     "w_rho": conversation_words(prefix),
                     "n_messages_prefix": len(prefix),
                     "n_participants_full": len(participants(conv.messages))})
    return pd.DataFrame(rows, columns=COLUMNS)


def save_predictions(predictions: pd.DataFrame, out_dir: str | Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    predictions.to_parquet(path, index=False)
    return path


def load_predictions(pred_dir: str | Path, split: str | None = "test") -> pd.DataFrame:
    """All prediction files of a folder in one frame, by default only the test rows."""
    files = sorted(Path(pred_dir).glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    predictions = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return predictions if split is None else predictions[predictions["split"] == split].reset_index(drop=True)
