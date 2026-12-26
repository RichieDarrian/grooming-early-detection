"""Prefix construction.

For a conversation with m messages, the prefix with proportion rho contains the
first ceil(rho * m) messages, and at least one. The word count of the prefix,
w_i(rho), is used as the review cost of the conversation.
"""

from __future__ import annotations

import math

import pandas as pd

from .data.schema import Conversation, Message, conversation_words, participants


def prefix_length(n_messages: int, rho: float) -> int:
    # round() removes floating point noise first, e.g. 0.3 * 10 = 3.0000000000000004 would give 4
    return max(1, min(n_messages, math.ceil(round(rho * n_messages, 9))))


def prefix_messages(conv: Conversation, rho: float) -> list[Message]:
    return conv.messages[: prefix_length(conv.n_messages, rho)]


def prefix_table(convs: list[Conversation], rhos: list[float]) -> pd.DataFrame:
    """One row per (conversation, rho) with prefix size and review cost."""
    rows = []
    for conv in convs:
        n_participants_full = len(participants(conv.messages))
        for rho in rhos:
            prefix = prefix_messages(conv, rho)
            rows.append({"conv_id": conv.conv_id,
                         "dataset": conv.dataset,
                         "split": conv.split,
                         "label": conv.label,
                         "rho": rho,
                         "n_messages_full": conv.n_messages,
                         "n_messages_prefix": len(prefix),
                         "w_rho": conversation_words(prefix),
                         "n_participants_full": n_participants_full,
                         "n_participants_prefix": len(participants(prefix))})
    return pd.DataFrame(rows)
