"""Common schema shared by PAN12 and PJZC (Section 3.4).

Every conversation, whatever its source, becomes a ``Conversation`` with an
ordered list of ``Message`` objects. All later steps only use this schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Message:
    author: str
    time: Optional[str]
    text: str
    line: Optional[int] = None  # original position, used as a tie-breaker when sorting


@dataclass
class Conversation:
    conv_id: str            # globally unique, e.g. "pan12:abc123" or "pjzc:42"
    dataset: str            # "pan12" or "pjzc"
    source: str             # e.g. "PJ chats", "ZIG chats", "Chit chats", "pan12-train"
    label: int              # 1 = predatory / groomer, 0 = non-predatory
    messages: list[Message] = field(default_factory=list)
    official_split: Optional[str] = None  # PAN12 only: "train" or "test"
    split: Optional[str] = None           # "train", "val", or "test" after splitting

    @property
    def n_messages(self) -> int:
        return len(self.messages)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        msgs = [Message(**m) for m in d.get("messages", [])]
        return cls(
            conv_id=d["conv_id"],
            dataset=d["dataset"],
            source=d["source"],
            label=int(d["label"]),
            messages=msgs,
            official_split=d.get("official_split"),
            split=d.get("split"),
        )


def n_words(text: str) -> int:
    """Word count used for conversation length and review cost (Eq. 3.4)."""
    return len(text.split())


def conversation_words(messages: list[Message]) -> int:
    return sum(n_words(m.text) for m in messages)


def participants(messages: list[Message]) -> list[str]:
    seen: dict[str, None] = {}
    for m in messages:
        seen.setdefault(m.author, None)
    return list(seen)
