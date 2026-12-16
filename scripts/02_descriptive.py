"""Step 2: descriptive analysis.

Runs on data/interim (before the length filter). If data/processed exists,
the label distribution is also reported per split.

Outputs (outputs/tables/descriptive/ and outputs/figures/descriptive/):
  label_distribution.csv        (i)
  length_summary.csv            (ii)  median and IQR per class
  structure_summary.csv         (iii) participants, turn balance
  participants.csv              (iii) participant counts per class
  distinctive_terms_<ds>.csv    (iv)  top TF-IDF terms per class, leak flag
  length_filter_candidates.csv  for choosing min_messages
  length_<ds>.png, participants_<ds>.png

Usage:
    python scripts/02_descriptive.py --datasets pjzc pan12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from groomdet import descriptive  # noqa: E402
from groomdet.data.io import conversations_path, load_conversations  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("descriptive")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["pjzc", "pan12"])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()
    cfg = load_config(args.config)
    table_dir = resolve(cfg["paths"]["outputs"]) / "tables" / "descriptive"
    figure_dir = resolve(cfg["paths"]["outputs"]) / "figures" / "descriptive"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    all_stats, split_stats, term_tables = [], [], []
    for dataset in args.datasets:
        path = conversations_path(cfg, "interim", dataset)
        if not path.exists():
            log.warning("Skipping %s: %s not found (run 01_build_dataset.py)", dataset, path)
            continue
        convs = load_conversations(path)
        all_stats.append(descriptive.conversation_stats(convs))
        # Terms are computed on training data only when splits exist, so the
        # test set never influences normalization choices.
        processed = conversations_path(cfg, "processed", dataset)
        if processed.exists():
            processed_convs = load_conversations(processed)
            split_stats.append(descriptive.conversation_stats(processed_convs))
            term_convs = [conv for conv in processed_convs if conv.split == "train"]
        else:
            term_convs = convs
        term_tables.append(descriptive.distinctive_terms(term_convs, top_k=args.top_k))
        log.info("%s: %d conversations analysed", dataset, len(convs))

    if not all_stats:
        raise SystemExit("No data found.")
    stats = pd.concat(all_stats, ignore_index=True)

    descriptive.label_distribution(stats.assign(split=None)).to_csv(table_dir / "label_distribution.csv",
                                                                    index=False)
    if split_stats:
        descriptive.label_distribution(pd.concat(split_stats, ignore_index=True)).to_csv(
            table_dir / "label_distribution_by_split.csv", index=False)
    descriptive.per_class_summary(stats, ["n_messages", "n_words"]).to_csv(
        table_dir / "length_summary.csv", index=False)
    descriptive.per_class_summary(stats, ["n_participants", "top_sender_share", "turn_balance",
                                          "speaker_switch_rate"]).to_csv(table_dir / "structure_summary.csv",
                                                                         index=False)
    participant_table = descriptive.participant_distribution(stats)
    participant_table.to_csv(table_dir / "participants.csv", index=False)
    descriptive.length_filter_candidates(stats).to_csv(table_dir / "length_filter_candidates.csv", index=False)
    for term_table in term_tables:
        if len(term_table):
            term_table.to_csv(table_dir / f"distinctive_terms_{term_table['dataset'].iloc[0]}.csv", index=False)

    descriptive.plot_length(stats, figure_dir)
    descriptive.plot_participants(participant_table, figure_dir)
    log.info("Tables in %s, figures in %s", table_dir, figure_dir)


if __name__ == "__main__":
    main()
