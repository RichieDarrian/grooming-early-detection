"""Load PAN12 (Zenodo record 3713280) into the common schema.

Files expected somewhere under ``root`` (sub-folders are searched)
  *training-corpus*.xml            official training conversations
  *training-corpus-predators*.txt  predator author IDs of the training corpus
  *test-corpus*.xml                official test conversations
  *groundtruth-problem1*.txt       predator author IDs of the test corpus

A conversation is labeled grooming (1) when at least one of its authors is a predator of its split.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from ..utils import get_logger
from .schema import Conversation, Message

log = get_logger(__name__)
FILE_PATTERNS = {
    "train_xml": "*training-corpus*.xml",
    "train_predators": "*training-corpus-predators*.txt",
    "test_xml": "*test-corpus*.xml",
    "test_predators": "*groundtruth-problem1*.txt",
}


def find_pan12_files(root: str | Path) -> dict[str, Path]:
    files = {}
    for key, pattern in FILE_PATTERNS.items():
        matches = sorted(Path(root).rglob(pattern))
        if not matches:
            raise FileNotFoundError(f"No file matching '{pattern}' under {root}")
        if len(matches) > 1:
            log.warning("Several files match %s, using %s", pattern, matches[0])
        files[key] = matches[0]
    return files


def read_predator_ids(path: str | Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def iter_pan12_xml(path: str | Path) -> Iterator[tuple[str, list[Message]]]:
    """Stream (conversation ID, messages) pairs, so the large XML file is never fully in memory."""
    for _, element in ET.iterparse(str(path)):
        if element.tag != "conversation":
            continue
        messages = []
        for position, msg in enumerate(element.findall("message"), 1):
            line = msg.get("line")
            messages.append(Message(author=(msg.findtext("author") or "").strip(),
                                    time=(msg.findtext("time") or "").strip() or None,
                                    text=msg.findtext("text") or "",
                                    line=int(line) if line and line.isdigit() else position))
        yield element.get("id"), messages
        element.clear()


def load_pan12(root: str | Path) -> list[Conversation]:
    files = find_pan12_files(root)
    convs = []
    for split in ("train", "test"):
        predators = read_predator_ids(files[f"{split}_predators"])
        split_convs = [
            Conversation(conv_id=f"pan12:{conv_id}", dataset="pan12", source=f"pan12-{split}",
                         label=int(any(m.author in predators for m in messages)), messages=messages,
                         official_split=split)
            for conv_id, messages in iter_pan12_xml(files[f"{split}_xml"])
        ]
        log.info("PAN12 %s has %d conversations, %d grooming", split, len(split_convs),
                 sum(c.label for c in split_convs))
        convs += split_convs
    return convs
