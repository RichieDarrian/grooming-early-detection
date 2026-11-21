"""The seven BF-PSR behavioral features used by M2 (Section 3.7).

All features are computed from the observed prefix only:
  1. start_time          time of the first message as a fraction of the day
  2. n_participants      number of distinct authors in the prefix
  3-7. word_share_1..5   share of words written by the 1st..5th most active author

``SHORTCUT_FEATURES`` are the two that may reflect the data source rather than
grooming behavior (in PJZC no grooming conversation has 3+ participants). M2 is
also trained without them as a shortcut check.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..data.preprocess import parse_minutes
from ..data.schema import Message

FEATURE_NAMES = ["start_time", "n_participants",
                 "word_share_1", "word_share_2", "word_share_3", "word_share_4", "word_share_5"]
SHORTCUT_FEATURES = ["start_time", "n_participants"]


def start_time_fraction(messages: list[Message]) -> float:
    for m in messages:
        t = parse_minutes(m.time)
        if t is not None:
            return t / 1440.0
    return np.nan


def word_shares(messages: list[Message], k: int = 5) -> np.ndarray:
    words = Counter()
    for m in messages:
        words[m.author] += len(m.text.split())
    total = sum(words.values())
    shares = sorted((v / total for v in words.values()), reverse=True) if total else []
    out = np.zeros(k)
    out[: min(k, len(shares))] = shares[:k]
    return out


def behavioral_features(messages: list[Message]) -> np.ndarray:
    n_part = len({m.author for m in messages})
    return np.concatenate([[start_time_fraction(messages), float(n_part)], word_shares(messages)])


def behavioral_matrix(prefixes: list[list[Message]], drop_shortcuts: bool = False) -> np.ndarray:
    X = np.vstack([behavioral_features(p) for p in prefixes]) if prefixes else np.zeros((0, 7))
    if drop_shortcuts:
        keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in SHORTCUT_FEATURES]
        X = X[:, keep]
    return X
