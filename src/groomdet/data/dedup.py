"""Duplicate removal (Section 3.4).

* Exact duplicates share the hash of their normalized, role-tokenized text.
* Near duplicates share the hash of a looser key (only letters and digits).
* Cross-dataset overlap: both datasets contain Perverted Justice transcripts,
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
_LOOSE_RE = re.compile(r"[^a-z0-9]+")


def _md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def exact_key(conv: Conversation) -> str:
    return _md5(conversation_text(conv.messages, with_roles=True))


def near_key(conv: Conversation) -> str:
    return _md5(_LOOSE_RE.sub("", conversation_text(conv.messages, with_roles=False).lower()))


def deduplicate(convs: list[Conversation]) -> tuple[list[Conversation], dict]:
    """Keep the first conversation of every duplicate group.

    Groups whose members disagree on the label are dropped completely, since
    we cannot tell which label is right.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    # Union exact and near keys into one grouping key per conversation
    parent = list(range(len(convs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[str, int] = {}
    for i, c in enumerate(convs):
        for key in (f"e:{exact_key(c)}", f"n:{near_key(c)}"):
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i
    for i in range(len(convs)):
        groups[find(i)].append(i)

    keep, n_dup, n_conflict = [], 0, 0
    for members in groups.values():
        labels = {convs[i].label for i in members}
        if len(labels) > 1:
            n_conflict += len(members)
            continue
        keep.append(min(members))
        n_dup += len(members) - 1
    keep.sort()
    report = {
        "input": len(convs),
        "duplicates_removed": n_dup,
        "label_conflicts_removed": n_conflict,
        "output": len(keep),
    }
    log.info("Dedup: %s", report)
    return [convs[i] for i in keep], report


def _message_keys(conv: Conversation, min_tokens: int) -> set[str]:
    keys = set()
    for m in conv.messages:
        if len(m.text.split()) >= min_tokens:
            keys.add(_md5(_LOOSE_RE.sub("", m.text.lower())))
    return keys


def cross_dataset_overlap(reference: list[Conversation], candidates: list[Conversation],
                          threshold: float = 0.5, min_tokens: int = 4) -> set[str]:
    """Return conv_ids in ``candidates`` that overlap with ``reference``.

    A candidate overlaps when its whole-conversation hash matches, or when at
    least ``threshold`` of its informative messages (>= ``min_tokens`` tokens)
    also occur somewhere in ``reference``.
    """
    ref_conv = {exact_key(c) for c in reference} | {near_key(c) for c in reference}
    ref_msgs: set[str] = set()
    for c in reference:
        ref_msgs |= _message_keys(c, min_tokens)

    flagged = set()
    for c in candidates:
        if exact_key(c) in ref_conv or near_key(c) in ref_conv:
            flagged.add(c.conv_id)
            continue
        keys = _message_keys(c, min_tokens)
        if keys and len(keys & ref_msgs) / len(keys) >= threshold:
            flagged.add(c.conv_id)
    log.info("Cross-dataset overlap: %d of %d candidates flagged", len(flagged), len(candidates))
    return flagged
