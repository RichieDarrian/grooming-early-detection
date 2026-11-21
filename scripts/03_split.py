"""Step 3: length filter + train/val/test split + prefix table.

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["pan12", "pjzc"], required=True)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--resplit", action="store_true", help="ignore an existing split file")
    args = ap.parse_args()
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
    tables = resolve(cfg["paths"]["outputs"]) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    prefix_table(convs, cfg["prefix"]["rhos"]).to_parquet(tables / f"prefix_{args.dataset}.parquet")

    counts = {s: {"total": sum(c.split == s for c in convs),
                  "positive": sum(c.split == s and c.label == 1 for c in convs)}
              for s in ("train", "val", "test")}
    save_json({"length_filter": filter_report, "splits": counts},
              tables / f"split_report_{args.dataset}.json")
    log.info("Splits: %s", counts)


if __name__ == "__main__":
    main()
