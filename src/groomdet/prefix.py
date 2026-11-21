"""Prefix construction (Section 3.6).

For a conversation with m messages, the prefix with proportion rho contains the
first ceil(rho * m) messages, and at least one. The word count of the prefix,
w_i(rho), is the review cost used later in Eq. 3.4.
"""

from __future__ import annotations

import math

import pandas as pd

from .data.schema import Conversation, Message, conversation_words, participants


def prefix_length(m: int, rho: float) -> int:
    # round() guards against floating point noise, e.g. 0.3 * 10 = 3.0000000000000004
    return max(1, min(m, math.ceil(round(rho * m, 9))))


def prefix_messages(conv: Conversation, rho: float) -> list[Message]:
    return conv.messages[: prefix_length(conv.n_messages, rho)]


def prefix_table(convs: list[Conversation], rhos: list[float]) -> pd.DataFrame:
    """One row per (conversation, rho) with prefix size and review cost."""
    rows = []
    for c in convs:
        n_part_full = len(participants(c.messages))
        for rho in rhos:
            msgs = prefix_messages(c, rho)
            rows.append({
                "conv_id": c.conv_id,
                "dataset": c.dataset,
                "split": c.split,
                "label": c.label,
                "rho": rho,
                "n_messages_full": c.n_messages,
                "n_messages_prefix": len(msgs),
                "w_rho": conversation_words(msgs),
                "n_participants_full": n_part_full,
                "n_participants_prefix": len(participants(msgs)),
            })
    return pd.DataFrame(rows)
