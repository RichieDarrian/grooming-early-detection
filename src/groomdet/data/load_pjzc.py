"""Load PJZC (BF-PSR repository, JsonData/PJZC.txt) into the common schema.

The file is JSON of the form ``{"conversation": [{"id", "source", "label",
"messages": [{"author", "time", "text"}, ...]}, ...]}`` (Milon-Flores & Cordeiro, 2022).
"""

from __future__ import annotations

import json
from pathlib import Path

from ..utils import get_logger
from .schema import Conversation, Message

log = get_logger(__name__)


def load_pjzc(path: str | Path) -> list[Conversation]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    raw_convs = raw["conversation"] if isinstance(raw, dict) else raw  # some copies are a bare list
    convs = []
    for raw in raw_convs:
        messages = [Message(author=str(m.get("author", "")).strip(),
                            time=str(m["time"]).strip() or None if m.get("time") is not None else None,
                            text=str(m.get("text") or ""),
                            line=position)
                    for position, m in enumerate(raw.get("messages", []), 1)]
        convs.append(Conversation(conv_id=f"pjzc:{raw['id']}", dataset="pjzc",
                                  source=str(raw.get("source", "unknown")), label=int(raw["label"]),
                                  messages=messages))
    log.info("PJZC has %d conversations, %d grooming", len(convs), sum(c.label for c in convs))
    return convs
