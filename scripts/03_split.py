"""Step 3. Length filter + train/val/test split + prefix table.

Run this after scripts/02_descriptive.py, once ``min_messages`` in
configs/data.yaml has been chosen.

Outputs:
  data/processed/<dataset>.jsonl.gz        conversations with a ``split`` field
  data/splits/<dataset>_split.csv          conversation IDs per split (commit this)
  outputs/tables/prefix_<dataset>.parquet  prefix sizes and review costs w_i(rho)

Usage:
    python scripts/03_split.py --dataset pjzc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groomdet.data.io import conversations_path, load_conversations, save_conversations  # noqa: E402
from groomdet.data.split import (apply_split_file, assign_splits, length_filter,  # noqa: E402
                                 save_split_file)
from groomdet.prefix import prefix_table  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve, save_json  # noqa: E402

log = get_logger("split")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pan12", "pjzc"], required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--resplit", action="store_true", help="ignore an existing split file")
    args = parser.parse_args()
    cfg = load_config(args.config)

    convs = load_conversations(conversations_path(cfg, "interim", args.dataset))
    convs, filter_report = length_filter(convs, int(cfg["min_messages"]))

    split_file = resolve(cfg["paths"]["splits"]) / f"{args.dataset}_split.csv"
    if split_file.exists() and not args.resplit:
        log.info("Reusing split file %s", split_file)
        convs = apply_split_file(convs, split_file)
    else:
        convs = assign_splits(convs, cfg)
        save_split_file(convs, split_file)

    save_conversations(convs, conversations_path(cfg, "processed", args.dataset))
    table_dir = resolve(cfg["paths"]["outputs"]) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    prefix_table(convs, cfg["prefix"]["rhos"]).to_parquet(table_dir / f"prefix_{args.dataset}.parquet")

    split_counts = {split: {"total": sum(conv.split == split for conv in convs),
                            "positive": sum(conv.split == split and conv.label == 1 for conv in convs)}
                    for split in ("train", "val", "test")}
    save_json({"length_filter": filter_report, "splits": split_counts},
              table_dir / f"split_report_{args.dataset}.json")
    log.info("Conversations per split %s", split_counts)


if __name__ == "__main__":
    main()
