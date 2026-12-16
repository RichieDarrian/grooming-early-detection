"""Memory-based input selection for long prefixes (D. Kim et al., 2025), used by M3.

When a prefix does not fit in the model's token limit we keep the most recent
messages, then add earlier messages in order of their cosine similarity to the
recent ones, and finally restore chronological order.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

EmbedFn = Callable[[list[str]], np.ndarray]


def tfidf_embed(texts: list[str]) -> np.ndarray:
    """Fallback embedding when no M1 encoder is available (fitted per conversation)."""
    try:
        return TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(texts).toarray()
    except ValueError:  # all texts empty
        return np.zeros((len(texts), 1))


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)
    return a @ b.T


def select_messages(texts: Sequence[str], token_counts: Sequence[int], budget: int,
                    embed_fn: Optional[EmbedFn] = None, recent_fraction: float = 0.5) -> list[int]:
    """Return the indices (in chronological order) of the messages to keep.

    ``texts`` and ``token_counts`` hold one entry per message, in chronological order.
    ``budget`` is the maximum total of tokens for the selected messages, and ``recent_fraction``
    the share of it reserved for the most recent messages.
    """
    n = len(texts)
    if n == 0:
        return []
    if sum(token_counts) <= budget:
        return list(range(n))

    # 1) most recent messages, newest first, until the recent budget is used
    recent, used = [], 0
    recent_budget = max(1, int(budget * recent_fraction))
    for i in range(n - 1, -1, -1):
        if used + token_counts[i] > recent_budget and recent:
            break
        if token_counts[i] > budget:  # a single giant message is kept alone
            return [i]
        recent.append(i)
        used += token_counts[i]
    recent_set = set(recent)
    earlier = [i for i in range(n) if i not in recent_set]
    if not earlier:
        return sorted(recent)

    # 2) earlier messages ranked by similarity to the recent ones
    embeddings = (embed_fn or tfidf_embed)(list(texts))
    recent_centroid = embeddings[recent].mean(axis=0, keepdims=True)
    similarity = _cosine(embeddings[earlier], recent_centroid).ravel()
    chosen = list(recent)
    for j in np.argsort(-similarity):
        i = earlier[j]
        if used + token_counts[i] <= budget:
            chosen.append(i)
            used += token_counts[i]
    return sorted(chosen)
