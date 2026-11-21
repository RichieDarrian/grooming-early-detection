"""Read and write conversation files in the common schema."""

from __future__ import annotations

from pathlib import Path

from ..utils import read_jsonl_gz, resolve, write_jsonl_gz
from .schema import Conversation


def conversations_path(cfg: dict, stage: str, dataset: str) -> Path:
    """stage is 'interim' or 'processed'."""
    return resolve(cfg["paths"][stage]) / f"{dataset}.jsonl.gz"


def save_conversations(convs: list[Conversation], path: str | Path) -> int:
    return write_jsonl_gz((c.to_dict() for c in convs), path)


def load_conversations(path: str | Path, split: str | None = None) -> list[Conversation]:
    out = []
    for d in read_jsonl_gz(path):
        if split is None or d.get("split") == split:
            out.append(Conversation.from_dict(d))
    return out


def load_processed(cfg: dict, dataset: str, split: str | None = None) -> list[Conversation]:
    return load_conversations(conversations_path(cfg, "processed", dataset), split)
