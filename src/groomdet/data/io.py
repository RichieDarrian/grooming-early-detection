"""Read and write conversation files in the common schema (one gzipped JSON line per conversation)."""

from __future__ import annotations

from pathlib import Path

from ..utils import read_jsonl_gz, resolve, write_jsonl_gz
from .schema import Conversation


def conversations_path(cfg: dict, stage: str, dataset: str) -> Path:
    """stage is "interim" (before the length filter) or "processed" (after it, with splits)."""
    return resolve(cfg["paths"][stage]) / f"{dataset}.jsonl.gz"


def save_conversations(convs: list[Conversation], path: str | Path) -> int:
    return write_jsonl_gz((conv.to_dict() for conv in convs), path)


def load_conversations(path: str | Path, split: str | None = None) -> list[Conversation]:
    """All conversations of a file, or only those of one split."""
    return [Conversation.from_dict(record) for record in read_jsonl_gz(path)
            if split is None or record.get("split") == split]


def load_processed(cfg: dict, dataset: str, split: str | None = None) -> list[Conversation]:
    return load_conversations(conversations_path(cfg, "processed", dataset), split)
