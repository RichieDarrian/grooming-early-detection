"""Common schema shared by PAN12 and PJZC.

Every conversation, whatever its source, becomes a ``Conversation`` with an ordered list of
``Message`` objects. All later steps only use this schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Message:
    author: str
    time: str | None
    text: str
    line: int | None = None  # position in the raw file, breaks ties when messages are sorted by time


@dataclass
class Conversation:
    conv_id: str                       # unique over both datasets, e.g. "pan12:abc123" or "pjzc:42"
    dataset: str                       # "pan12" or "pjzc"
    source: str                        # e.g. "PJ chats", "ZIG chats", "Chit chats", "pan12-train"
    label: int                         # 1 = grooming, 0 = non-grooming
    messages: list[Message] = field(default_factory=list)
    official_split: str | None = None  # PAN12 only, "train" or "test"
    split: str | None = None           # "train", "val", or "test" once the data is split

    @property
    def n_messages(self) -> int:
        return len(self.messages)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict) -> Conversation:
        return cls(conv_id=record["conv_id"], dataset=record["dataset"], source=record["source"],
                   label=int(record["label"]), messages=[Message(**m) for m in record["messages"]],
                   official_split=record.get("official_split"), split=record.get("split"))


def n_words(text: str) -> int:
    """Word count, used for conversation length and as the review cost."""
    return len(text.split())


def conversation_words(messages: list[Message]) -> int:
    return sum(n_words(m.text) for m in messages)


def participants(messages: list[Message]) -> list[str]:
    """Distinct authors in order of their first message."""
    return list(dict.fromkeys(m.author for m in messages))
