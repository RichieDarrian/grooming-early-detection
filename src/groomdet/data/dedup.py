"""Duplicate removal.

* Exact duplicates share the hash of their normalized, role-tokenized text.
* Near duplicates share the hash of a looser key (only letters and digits).
* Cross-dataset overlap. Both datasets contain Perverted Justice transcripts,
  but they are cut into conversations differently, so whole-conversation
  hashes miss many overlaps. ``cross_dataset_overlap`` therefore also checks
  message-level overlap before any cross-dataset test.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from ..utils import get_logger
from .preprocess import conversation_text
from .schema import Conversation

log = get_logger(__name__)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def exact_key(conv: Conversation) -> str:
    return _md5(conversation_text(conv.messages, with_roles=True))


def near_key(conv: Conversation) -> str:
    return _md5(NON_ALNUM_RE.sub("", conversation_text(conv.messages, with_roles=False).lower()))


def deduplicate(convs: list[Conversation]) -> tuple[list[Conversation], dict]:
    """Keep the first conversation of every duplicate group.

    Groups whose members disagree on the label are dropped completely, since
    we cannot tell which label is right.
    """
    # Union-find over conversation indices. Two conversations that share an exact or a near
    # key end up in the same group, also through a chain (a ~ b exact, b ~ c near).
    parent = list(range(len(convs)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_with_key: dict[str, int] = {}
    for index, conv in enumerate(convs):
        for key in (f"exact:{exact_key(conv)}", f"near:{near_key(conv)}"):
            if key in first_with_key:
                parent[find(index)] = find(first_with_key[key])
            else:
                first_with_key[key] = index
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(convs)):
        groups[find(index)].append(index)

    keep, n_duplicates, n_conflicts = [], 0, 0
    for members in groups.values():
        if len({convs[index].label for index in members}) > 1:
            n_conflicts += len(members)
            continue
        keep.append(min(members))
        n_duplicates += len(members) - 1
    keep.sort()
    report = {
        "input": len(convs),
        "duplicates_removed": n_duplicates,
        "label_conflicts_removed": n_conflicts,
        "output": len(keep),
    }
    log.info("Deduplication %s", report)
    return [convs[index] for index in keep], report


def _message_keys(conv: Conversation, min_tokens: int) -> set[str]:
    """Hashes of the messages long enough to be informative ("ok" or "lol" occur everywhere)."""
    return {_md5(NON_ALNUM_RE.sub("", msg.text.lower())) for msg in conv.messages
            if len(msg.text.split()) >= min_tokens}


def cross_dataset_overlap(reference: list[Conversation], candidates: list[Conversation],
                          threshold: float = 0.5, min_tokens: int = 4) -> set[str]:
    """Return conv_ids in ``candidates`` that overlap with ``reference``.

    A candidate overlaps when its whole-conversation hash matches, or when at
    least ``threshold`` of its informative messages (>= ``min_tokens`` tokens)
    also occur somewhere in ``reference``.
    """
    reference_conv_keys = {exact_key(conv) for conv in reference} | {near_key(conv) for conv in reference}
    reference_msg_keys = set().union(*(_message_keys(conv, min_tokens) for conv in reference))

    flagged = set()
    for conv in candidates:
        if exact_key(conv) in reference_conv_keys or near_key(conv) in reference_conv_keys:
            flagged.add(conv.conv_id)
            continue
        msg_keys = _message_keys(conv, min_tokens)
        if msg_keys and len(msg_keys & reference_msg_keys) / len(msg_keys) >= threshold:
            flagged.add(conv.conv_id)
    log.info("Cross-dataset overlap flagged %d of %d candidates", len(flagged), len(candidates))
    return flagged
