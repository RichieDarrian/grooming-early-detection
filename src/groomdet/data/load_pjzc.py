"""Load PJZC (BF-PSR repository, JsonData/PJZC.txt) into the common schema.

The file is JSON of the form ``{"conversation": [{"id", "source", "label",
"messages": [{"author", "time", "text"}, ...]}, ...]}`` (Milon-Flores &
Cordeiro, 2022).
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
    convs = raw["conversation"] if isinstance(raw, dict) else raw
    out: list[Conversation] = []
    for c in convs:
        msgs = [
            Message(
                author=str(m.get("author", "")).strip(),
                time=(str(m.get("time")).strip() or None) if m.get("time") is not None else None,
                text=str(m.get("text") or ""),
                line=i + 1,
            )
            for i, m in enumerate(c.get("messages", []))
        ]
        out.append(
            Conversation(
                conv_id=f"pjzc:{c['id']}",
                dataset="pjzc",
                source=str(c.get("source", "unknown")),
                label=int(c["label"]),
                messages=msgs,
            )
        )
    log.info("PJZC: %d conversations, %d grooming", len(out), sum(c.label for c in out))
    return out
