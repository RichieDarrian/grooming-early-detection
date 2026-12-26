"""Two leakage checks on the processed data. Only counts and shares are printed, never message text.

1. Source artifacts. A term that marks grooming in one dataset but is almost absent from the other
   dataset probably reflects how that source was collected, not grooming behavior. Placeholder rates
   (<url>, <email>, <num>) that differ strongly between the classes are reported for the same reason.
2. Train-test overlap within one dataset. A transcript cut into several conversations can land in
   train and test at the same time. Deduplication only removes copies, so this is checked separately.

Outputs (outputs/tables/leakage/):
  term_specificity.csv   top grooming terms per dataset and how common they are in the other dataset
  placeholder_rates.csv  share of messages with each placeholder, per dataset and class
  within_overlap.csv     test conversations that share messages with train or validation

The term file holds single words and placeholders only. Keep it private like the data itself.

Usage:
    python scripts/check_leakage.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from groomdet.data.dedup import cross_dataset_overlap  # noqa: E402
from groomdet.data.io import load_processed  # noqa: E402
from groomdet.data.preprocess import EMAIL_TOKEN, NUM_TOKEN, URL_TOKEN, conversation_text  # noqa: E402
from groomdet.descriptive import ROLE_RE  # noqa: E402
from groomdet.utils import load_config, resolve  # noqa: E402

DATASETS = ["pjzc", "pan12"]
OTHER = {"pjzc": "pan12", "pan12": "pjzc"}
ABSENT_RATE = 0.001  # a term in fewer than 0.1% of the other dataset's conversations counts as absent there


def conversation_docs(convs) -> list[str]:
    """Text of each conversation without role tokens, the same input as descriptive.distinctive_terms."""
    return [ROLE_RE.sub(" ", conversation_text(conv.messages, with_roles=False)) for conv in convs]


def term_specificity(train: dict, top_k: int) -> pd.DataFrame:
    """Top grooming terms of each dataset (by smoothed log-odds of appearing in a grooming
    conversation) and their document rate and log-odds in the other dataset."""
    docs = {dataset: conversation_docs(convs) for dataset, convs in train.items()}
    labels = {dataset: np.array([conv.label for conv in convs]) for dataset, convs in train.items()}
    # One vocabulary for both datasets, binary counts = in how many conversations a term appears.
    # min_df=5 drops rare typos and names, as in the descriptive step.
    vectorizer = CountVectorizer(binary=True, min_df=5, token_pattern=r"(?u)<\w+>|\b\w\w+\b")
    vectorizer.fit(docs["pjzc"] + docs["pan12"])
    vocab = np.array(vectorizer.get_feature_names_out())

    stats = {}
    for dataset in DATASETS:
        present = vectorizer.transform(docs[dataset])
        n_grooming, n_other = labels[dataset].sum(), (1 - labels[dataset]).sum()
        in_grooming = np.asarray(present[labels[dataset] == 1].sum(axis=0)).ravel()
        in_other = np.asarray(present[labels[dataset] == 0].sum(axis=0)).ravel()
        # Add-one smoothing, so a term absent from one class still gets a finite log-odds
        rate_grooming = (in_grooming + 1) / (n_grooming + 2)
        rate_other = (in_other + 1) / (n_other + 2)
        stats[dataset] = {"log_odds": np.log(rate_grooming / rate_other),
                          "doc_rate": (in_grooming + in_other) / len(docs[dataset]),
                          "rate_grooming": in_grooming / n_grooming}

    rows = []
    for dataset in DATASETS:
        own, other = stats[dataset], stats[OTHER[dataset]]
        # Only terms used by at least 1% of the grooming conversations, so one-off words do not dominate
        candidates = np.flatnonzero(own["rate_grooming"] >= 0.01)
        top = candidates[np.argsort(-own["log_odds"][candidates])[:top_k]]
        for rank, term_index in enumerate(top, 1):
            if other["doc_rate"][term_index] < ABSENT_RATE:
                status = "absent in other dataset"
            elif other["log_odds"][term_index] > 0:
                status = "also grooming in other dataset"
            else:
                status = "not grooming in other dataset"
            rows.append({"dataset": dataset,
                         "rank": rank,
                         "term": vocab[term_index],
                         "log_odds": own["log_odds"][term_index],
                         "rate_grooming": own["rate_grooming"][term_index],
                         "doc_rate_other_dataset": other["doc_rate"][term_index],
                         "log_odds_other_dataset": other["log_odds"][term_index],
                         "status": status})
    return pd.DataFrame(rows)


def placeholder_rates(train: dict) -> pd.DataFrame:
    """Share of messages that contain each placeholder, per dataset and class."""
    rows = []
    for dataset, convs in train.items():
        for label in (0, 1):
            texts = [msg.text for conv in convs if conv.label == label for msg in conv.messages]
            row = {"dataset": dataset, "class": "grooming" if label else "non-grooming", "messages": len(texts)}
            for token in (URL_TOKEN, EMAIL_TOKEN, NUM_TOKEN):
                row[token] = sum(token in text for text in texts) / max(1, len(texts))
            rows.append(row)
    return pd.DataFrame(rows)


def within_overlap(cfg: dict, dataset: str, thresholds: list[float], min_tokens: int) -> pd.DataFrame:
    """Test conversations of which at least ``threshold`` of the informative messages also occur in
    train or validation of the same dataset, per class."""
    seen = load_processed(cfg, dataset, "train") + load_processed(cfg, dataset, "val")
    test = load_processed(cfg, dataset, "test")
    label_of = {conv.conv_id: conv.label for conv in test}
    n_test = {label: sum(conv.label == label for conv in test) for label in (0, 1)}
    rows = []
    for threshold in thresholds:
        flagged = cross_dataset_overlap(seen, test, threshold, min_tokens)
        for label in (0, 1):
            n_flagged = sum(label_of[conv_id] == label for conv_id in flagged)
            rows.append({"dataset": dataset,
                         "min_share_of_messages": threshold,
                         "class": "grooming" if label else "non-grooming",
                         "test_conversations": n_test[label],
                         "overlapping": n_flagged,
                         "overlapping_pct": 100 * n_flagged / max(1, n_test[label])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--top-k", type=int, default=30, help="grooming terms checked per dataset")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.2, 0.01], help="share of a test conversation's messages that must also occur in train or validation")
    args = parser.parse_args()
    cfg = load_config(args.data_config)
    table_dir = resolve(cfg["paths"]["outputs"]) / "tables" / "leakage"
    table_dir.mkdir(parents=True, exist_ok=True)

    # Check 1 uses training data only, so the test set never shapes a cleaning decision
    train = {dataset: load_processed(cfg, dataset, "train") for dataset in DATASETS}
    terms = term_specificity(train, args.top_k)
    terms.to_csv(table_dir / "term_specificity.csv", index=False)
    placeholders = placeholder_rates(train)
    placeholders.to_csv(table_dir / "placeholder_rates.csv", index=False)

    # Check 2, with the same minimum message length as the cross-dataset check
    min_tokens = cfg["cross_dataset"]["min_tokens"]
    overlap = pd.concat([within_overlap(cfg, dataset, args.thresholds, min_tokens) for dataset in DATASETS], ignore_index=True)
    overlap.to_csv(table_dir / "within_overlap.csv", index=False)

    print("\nCheck 1a. Status of the top grooming terms of each dataset (number of terms)")
    print(pd.crosstab(terms.dataset, terms.status).to_string())
    print("\nCheck 1b. Share of training messages with each placeholder")
    print(placeholders.round(4).to_string(index=False))
    print("\nCheck 2. Test conversations that share messages with train or validation of the same dataset")
    print(overlap.round(2).to_string(index=False))
    print(f"\nTables in {table_dir}")


if __name__ == "__main__":
    main()
