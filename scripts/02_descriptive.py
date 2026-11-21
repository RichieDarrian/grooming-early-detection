"""Step 2: descriptive analysis (Section 3.5, Table 3.2).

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

from groomdet import descriptive as D  # noqa: E402
from groomdet.data.io import conversations_path, load_conversations  # noqa: E402
from groomdet.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("descriptive")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pjzc", "pan12"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--top-k", type=int, default=30)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_t = resolve(cfg["paths"]["outputs"]) / "tables" / "descriptive"
    out_f = resolve(cfg["paths"]["outputs"]) / "figures" / "descriptive"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)

    all_stats, split_stats, terms = [], [], []
    for ds in args.datasets:
        path = conversations_path(cfg, "interim", ds)
        if not path.exists():
            log.warning("Skipping %s: %s not found (run 01_build_dataset.py)", ds, path)
            continue
        convs = load_conversations(path)
        all_stats.append(D.conversation_stats(convs))
        # Terms are computed on training data only when splits exist, so the
        # test set never influences normalization choices.
        processed = conversations_path(cfg, "processed", ds)
        if processed.exists():
            proc = load_conversations(processed)
            split_stats.append(D.conversation_stats(proc))
            term_convs = [c for c in proc if c.split == "train"]
        else:
            term_convs = convs
        terms.append(D.distinctive_terms(term_convs, top_k=args.top_k))
        log.info("%s: %d conversations analysed", ds, len(convs))

    if not all_stats:
        raise SystemExit("No data found.")
    stats = pd.concat(all_stats, ignore_index=True)

    D.label_distribution(stats.assign(split=None)).to_csv(out_t / "label_distribution.csv", index=False)
    if split_stats:
        D.label_distribution(pd.concat(split_stats, ignore_index=True)).to_csv(
            out_t / "label_distribution_by_split.csv", index=False)
    D.per_class_summary(stats, ["n_messages", "n_words"]).to_csv(out_t / "length_summary.csv", index=False)
    D.per_class_summary(stats, ["n_participants", "top_sender_share", "turn_balance",
                                "speaker_switch_rate"]).to_csv(out_t / "structure_summary.csv", index=False)
    part = D.participant_distribution(stats)
    part.to_csv(out_t / "participants.csv", index=False)
    D.length_filter_candidates(stats).to_csv(out_t / "length_filter_candidates.csv", index=False)
    for t in terms:
        if len(t):
            t.to_csv(out_t / f"distinctive_terms_{t['dataset'].iloc[0]}.csv", index=False)

    D.plot_length(stats, out_f)
    D.plot_participants(part, out_f)
    log.info("Tables in %s, figures in %s", out_t, out_f)


if __name__ == "__main__":
    main()
