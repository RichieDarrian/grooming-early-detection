"""Step 1. Raw files -> common schema -> normalized, anonymized, deduplicated.

Writes data/interim/<dataset>.jsonl.gz (no length filter yet, so the
descriptive analysis can show what the filter would remove).

Usage:
    python scripts/01_build_dataset.py --dataset pjzc
    python scripts/01_build_dataset.py --dataset pan12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groomdet.data.dedup import deduplicate  # noqa: E402
from groomdet.data.io import conversations_path, save_conversations  # noqa: E402
from groomdet.data.load_pan12 import load_pan12  # noqa: E402
from groomdet.data.load_pjzc import load_pjzc  # noqa: E402
from groomdet.data.preprocess import preprocess_conversation  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve, save_json  # noqa: E402

log = get_logger("build_dataset")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pan12", "pjzc"], required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.dataset == "pan12":
        convs = load_pan12(resolve(cfg["paths"]["raw_pan12"]))
    else:
        convs = load_pjzc(resolve(cfg["paths"]["raw_pjzc"]))
    n_raw = len(convs)

    convs = [preprocess_conversation(conv, cfg) for conv in convs]
    # A conversation can be empty after normalization, e.g. when it only held whitespace
    n_empty = sum(conv.n_messages == 0 for conv in convs)
    convs = [conv for conv in convs if conv.n_messages > 0]
    convs, dedup_report = deduplicate(convs)

    out_path = conversations_path(cfg, "interim", args.dataset)
    save_conversations(convs, out_path)
    report = {"dataset": args.dataset,
              "raw": n_raw,
              "empty_after_normalization": n_empty,
              "dedup": dedup_report,
              "saved": len(convs),
              "path": str(out_path)}
    save_json(report, resolve(cfg["paths"]["outputs"]) / "tables" / f"build_report_{args.dataset}.json")
    log.info("Saved %d conversations to %s", len(convs), out_path)


if __name__ == "__main__":
    main()
