"""Create small synthetic datasets in the PAN12 and PJZC formats.

The text is random filler with a few class-dependent cue words, so every
step of the pipeline can be tested end to end without touching the real
(sensitive) data. Never use these files for results.

Usage:
    python scripts/make_synthetic_data.py --out data/synthetic
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from xml.sax.saxutils import escape

FILLER = ("hi hello ok yeah lol what how are you doing today school game music movie later sure nice cool idk maybe tonight weekend homework phone").split()
POS_CUES = "kite harbor lantern velvet".split()
NEG_CUES = "piano river garden ticket".split()


def make_conv(rng: random.Random, label: int) -> tuple[list[dict], list[str]]:
    n_msgs = rng.randint(3, 40)
    n_auth = 2 if label == 1 else rng.choice([2, 2, 3, 4])
    authors = [f"user{rng.randint(1000, 9999)}" for _ in range(n_auth)]
    cues = POS_CUES if label == 1 else NEG_CUES
    hour, minute = rng.randint(0, 23), rng.randint(0, 59)
    msgs = []
    for i in range(n_msgs):
        words = rng.choices(FILLER, k=rng.randint(1, 12))
        if rng.random() < 0.35 + 0.4 * (i / n_msgs):
            words.insert(rng.randint(0, len(words)), rng.choice(cues))
        if rng.random() < 0.05:
            words.append("http://example.com/x")
        minute += rng.randint(0, 3)
        hour, minute = (hour + minute // 60) % 24, minute % 60
        msgs.append({"author": authors[i % n_auth] if rng.random() < 0.8 else rng.choice(authors),
                     "time": f"{hour:02d}:{minute:02d}",
                     "text": " ".join(words)})
    return msgs, authors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--pos-rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "pan12").mkdir(parents=True, exist_ok=True)

    # PJZC format
    convs = []
    for i in range(args.n):
        label = int(rng.random() < args.pos_rate)
        msgs, _ = make_conv(rng, label)
        convs.append({"id": i,
                      "source": "PJ chats" if label else rng.choice(["ZIG chats", "Chit chats"]),
                      "label": str(label),
                      "messages": msgs})
    convs.append(dict(convs[0], id=args.n))  # one exact duplicate to exercise dedup
    with open(out / "PJZC.txt", "w", encoding="utf-8") as f:
        json.dump({"conversation": convs}, f)

    # PAN12 format
    for split in ("training-corpus", "test-corpus"):
        predators, parts = set(), ["<?xml version='1.0' encoding='UTF-8'?>", "<conversations>"]
        for i in range(args.n):
            label = int(rng.random() < args.pos_rate)
            msgs, authors = make_conv(rng, label)
            if label:
                predators.add(authors[0])
            parts.append(f'<conversation id="{split[:3]}{i:05d}">')
            for j, m in enumerate(msgs, 1):
                parts.append(f'<message line="{j}"><author>{m["author"]}</author><time>{m["time"]}</time><text>{escape(m["text"])}</text></message>')
            parts.append("</conversation>")
        parts.append("</conversations>")
        stem = "pan12-sexual-predator-identification-" + split
        (out / "pan12" / f"{stem}-2012.xml").write_text("\n".join(parts), encoding="utf-8")
        gt = (f"{stem}-predators-2012.txt" if split.startswith("training") else "pan12-sexual-predator-identification-groundtruth-problem1.txt")
        (out / "pan12" / gt).write_text("\n".join(sorted(predators)), encoding="utf-8")
    print(f"Synthetic data written to {out}")


if __name__ == "__main__":
    main()
