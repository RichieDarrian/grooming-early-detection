"""Length filter and train / validation / test splits.

* PAN12 keeps its official train/test split, 15% of train becomes validation.
* PJZC is split 70/15/15, stratified by label.
Split assignments are written to ``data/splits/<dataset>_split.csv`` so that
every run (and every team member) uses exactly the same conversations.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils import get_logger
from .schema import Conversation

log = get_logger(__name__)


def length_filter(convs: list[Conversation], min_messages: int) -> tuple[list[Conversation], dict]:
    """Drop conversations with fewer than ``min_messages`` messages, too short to judge early."""
    kept = [c for c in convs if c.n_messages >= min_messages]
    removed = [c for c in convs if c.n_messages < min_messages]
    report = {
        "min_messages": min_messages,
        "removed_total": len(removed),
        "removed_positive": sum(c.label for c in removed),
        "removed_negative": sum(1 - c.label for c in removed),
        "kept_total": len(kept),
        "kept_positive": sum(c.label for c in kept),
    }
    log.info("Length filter %s", report)
    return kept, report


def assign_splits(convs: list[Conversation], cfg: dict) -> list[Conversation]:
    """Label every conversation of one dataset as train, val, or test (stratified by label)."""
    if not convs:
        return convs
    dataset = convs[0].dataset
    seed = cfg.get("seed", 42)
    split_cfg = cfg.get("split", {})
    ids = [c.conv_id for c in convs]
    labels = [c.label for c in convs]
    split_of: dict[str, str] = {}

    if dataset == "pan12":
        train = [c for c in convs if c.official_split == "train"]
        test = [c for c in convs if c.official_split == "test"]
        train_ids, val_ids = train_test_split(
            [c.conv_id for c in train],
            test_size=split_cfg.get("pan12_val_fraction", 0.15),
            stratify=[c.label for c in train],
            random_state=seed,
        )
        split_of.update({conv_id: "train" for conv_id in train_ids})
        split_of.update({conv_id: "val" for conv_id in val_ids})
        split_of.update({c.conv_id: "test" for c in test})
    else:  # PJZC has no official split, so the test set is cut off first and then validation from the rest
        test_size = split_cfg.get("pjzc_test", 0.15)
        val_size = split_cfg.get("pjzc_val", 0.15)
        rest_ids, test_ids, rest_labels, _ = train_test_split(
            ids, labels, test_size=test_size, stratify=labels, random_state=seed)
        train_ids, val_ids = train_test_split(
            rest_ids, test_size=val_size / (1 - test_size), stratify=rest_labels, random_state=seed)
        split_of.update({conv_id: "train" for conv_id in train_ids})
        split_of.update({conv_id: "val" for conv_id in val_ids})
        split_of.update({conv_id: "test" for conv_id in test_ids})

    return [replace(c, split=split_of[c.conv_id]) for c in convs]


def save_split_file(convs: list[Conversation], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    split_table = pd.DataFrame({"conv_id": [c.conv_id for c in convs],
                       "label": [c.label for c in convs],
                       "split": [c.split for c in convs]})
    split_table.sort_values("conv_id").to_csv(path, index=False)


def apply_split_file(convs: list[Conversation], path: str | Path) -> list[Conversation]:
    """Reuse an existing split file instead of re-splitting."""
    split_table = pd.read_csv(path)
    split_of = dict(zip(split_table.conv_id, split_table.split))
    missing = [c.conv_id for c in convs if c.conv_id not in split_of]
    if missing:
        raise ValueError(f"{len(missing)} conversations are not in {path}. Delete it to re-split")
    return [replace(c, split=split_of[c.conv_id]) for c in convs]
