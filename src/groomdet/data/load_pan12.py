"""Load PAN12 (Zenodo record 3713280) into the common schema (Sections 3.3, 3.4).

Expected files somewhere under ``root`` (sub-folders are searched):
  * ``*training-corpus*.xml``           official training conversations
  * ``*training-corpus-predators*.txt`` predator author IDs (training)
  * ``*test-corpus*.xml``               official test conversations
  * ``*groundtruth-problem1*.txt``      predator author IDs (test)

A conversation is labeled predatory (1) if at least one of its authors is in
the predator ground truth of its split.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from ..utils import get_logger
from .schema import Conversation, Message

log = get_logger(__name__)


def _find_one(root: Path, pattern: str, exclude: str | None = None) -> Path:
    hits = [p for p in root.rglob(pattern) if not (exclude and exclude in p.name)]
    if not hits:
        raise FileNotFoundError(f"No file matching '{pattern}' under {root}")
    if len(hits) > 1:
        log.warning("Several files match %s, using %s", pattern, hits[0])
    return sorted(hits)[0]


def find_pan12_files(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    return {
        "train_xml": _find_one(root, "*training-corpus*.xml"),
        "train_predators": _find_one(root, "*training-corpus-predators*.txt"),
        "test_xml": _find_one(root, "*test-corpus*.xml"),
        "test_predators": _find_one(root, "*groundtruth-problem1*.txt"),
    }


def read_predator_ids(path: str | Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def iter_pan12_xml(path: str | Path) -> Iterator[tuple[str, list[Message]]]:
    """Stream (conversation_id, messages) pairs without loading the whole XML."""
    for _, elem in ET.iterparse(str(path), events=("end",)):
        if elem.tag != "conversation":
            continue
        cid = elem.get("id")
        msgs: list[Message] = []
        for i, m in enumerate(elem.findall("message")):
            line = m.get("line")
            msgs.append(
                Message(
                    author=(m.findtext("author") or "").strip(),
                    time=(m.findtext("time") or "").strip() or None,
                    text=m.findtext("text") or "",
                    line=int(line) if line and line.isdigit() else i + 1,
                )
            )
        elem.clear()
        yield cid, msgs


def load_pan12(root: str | Path) -> list[Conversation]:
    files = find_pan12_files(root)
    out: list[Conversation] = []
    for split in ("train", "test"):
        predators = read_predator_ids(files[f"{split}_predators"])
        n_pos = 0
        for cid, msgs in iter_pan12_xml(files[f"{split}_xml"]):
            label = int(any(m.author in predators for m in msgs))
            n_pos += label
            out.append(
                Conversation(
                    conv_id=f"pan12:{cid}",
                    dataset="pan12",
                    source=f"pan12-{split}",
                    label=label,
                    messages=msgs,
                    official_split=split,
                )
            )
        log.info("PAN12 %s: %d conversations, %d predatory", split,
                 sum(c.official_split == split for c in out), n_pos)
    return out
