"""The seven BF-PSR behavioral features used by M2.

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
    """Time of the first message with a valid time stamp, 0 = midnight, 0.5 = noon."""
    for msg in messages:
        minutes = parse_minutes(msg.time)
        if minutes is not None:
            return minutes / 1440.0
    return np.nan


def word_shares(messages: list[Message], k: int = 5) -> np.ndarray:
    """Share of all words per author, largest first, padded with zeros to ``k`` authors."""
    words_per_author = Counter()
    for msg in messages:
        words_per_author[msg.author] += len(msg.text.split())
    total = sum(words_per_author.values())
    shares = sorted((n / total for n in words_per_author.values()), reverse=True) if total else []
    top_shares = np.zeros(k)
    top_shares[: min(k, len(shares))] = shares[:k]
    return top_shares


def behavioral_features(messages: list[Message]) -> np.ndarray:
    n_participants = len({msg.author for msg in messages})
    return np.concatenate([[start_time_fraction(messages), float(n_participants)], word_shares(messages)])


def behavioral_matrix(prefixes: list[list[Message]], drop_shortcuts: bool = False) -> np.ndarray:
    """One row of FEATURE_NAMES per prefix (without SHORTCUT_FEATURES for M2-NS)."""
    features = (np.vstack([behavioral_features(prefix) for prefix in prefixes]) if prefixes
                else np.zeros((0, len(FEATURE_NAMES))))
    if drop_shortcuts:
        features = features[:, [i for i, name in enumerate(FEATURE_NAMES) if name not in SHORTCUT_FEATURES]]
    return features
