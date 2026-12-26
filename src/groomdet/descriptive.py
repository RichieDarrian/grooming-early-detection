"""Descriptive analysis.

Only aggregated statistics are produced. No raw messages are written to any
table or figure.

(i)   label distribution and prevalence per dataset and split
(ii)  conversation length in messages and words, per class
(iii) number of participants and turn-taking balance
(iv)  most distinctive terms per class (TF-IDF), with a leakage flag
Plus how many conversations a minimum-length filter would remove, to help
choose ``min_messages``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from .data.preprocess import conversation_text  # noqa: E402
from .data.schema import Conversation, conversation_words, participants  # noqa: E402

CLASS_NAMES = {0: "non-grooming", 1: "grooming"}
ROLE_RE = re.compile(r"\[(?:[A-Z]|P\d+)\]")


def conversation_stats(convs: list[Conversation]) -> pd.DataFrame:
    """One row per conversation with the structural statistics used below."""
    rows = []
    for conv in convs:
        messages_per_author = Counter(msg.author for msg in conv.messages)
        n_participants = len(participants(conv.messages))
        n_messages = max(1, conv.n_messages)
        top_sender_share = max(messages_per_author.values()) / n_messages if messages_per_author else np.nan
        # Turn-taking balance is the normalized entropy, 1 = perfectly even, 0 = one person sends everything
        if n_participants > 1:
            shares = np.array(list(messages_per_author.values())) / n_messages
            turn_balance = -(shares * np.log(shares)).sum() / np.log(n_participants)
        else:
            turn_balance = 0.0
        n_switches = sum(msg.author != next_msg.author for msg, next_msg in zip(conv.messages, conv.messages[1:]))
        rows.append({"conv_id": conv.conv_id,
                     "dataset": conv.dataset,
                     "source": conv.source,
                     "split": conv.split,
                     "label": conv.label,
                     "class": CLASS_NAMES[conv.label],
                     "n_messages": conv.n_messages,
                     "n_words": conversation_words(conv.messages),
                     "n_participants": n_participants,
                     "top_sender_share": top_sender_share,
                     "turn_balance": turn_balance,
                     "speaker_switch_rate": n_switches / max(1, conv.n_messages - 1)})
    return pd.DataFrame(rows)


# (i) ---------------------------------------------------------------------------

def label_distribution(stats: pd.DataFrame) -> pd.DataFrame:
    """Conversations, grooming count, and prevalence per source plus an ALL row per group."""
    group = ["dataset", "split"] if stats["split"].notna().any() else ["dataset"]
    per_source = (stats.groupby(group + ["source"], dropna=False)["label"] .agg(conversations="size", positive="sum").reset_index())
    total = (stats.groupby(group, dropna=False)["label"] .agg(conversations="size", positive="sum").reset_index())
    total["source"] = "ALL"
    labels = pd.concat([per_source, total], ignore_index=True)
    labels["prevalence_pct"] = 100 * labels["positive"] / labels["conversations"]
    return labels.sort_values(group + ["source"]).reset_index(drop=True)


# (ii) and (iii) ----------------------------------------------------------------

def per_class_summary(stats: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for (dataset, class_name), group in stats.groupby(["dataset", "class"]):
        for col in columns:
            values = group[col].dropna()
            rows.append({"dataset": dataset,
                         "class": class_name,
                         "variable": col,
                         "n": len(values),
                         "mean": values.mean(),
                         "median": values.median(),
                         "q1": values.quantile(0.25),
                         "q3": values.quantile(0.75),
                         "iqr": values.quantile(0.75) - values.quantile(0.25),
                         "min": values.min(),
                         "max": values.max()})
    return pd.DataFrame(rows)


def participant_distribution(stats: pd.DataFrame) -> pd.DataFrame:
    """Share of each class with 1, 2, 3, 4, or 5+ participants."""
    binned = stats.assign(participants=stats["n_participants"].clip(upper=5).astype(int).astype(str) .replace({"5": "5+"}))
    table = (binned.groupby(["dataset", "class", "participants"]).size() .rename("conversations").reset_index())
    class_total = table.groupby(["dataset", "class"])["conversations"].transform("sum")
    table["pct_of_class"] = 100 * table["conversations"] / class_total
    return table


def length_filter_candidates(stats: pd.DataFrame, thresholds=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20)) -> pd.DataFrame:
    """How many conversations (per class) each minimum-length threshold would remove."""
    rows = []
    for dataset, group in stats.groupby("dataset"):
        for min_messages in thresholds:
            removed = group[group["n_messages"] < min_messages]
            kept = group[group["n_messages"] >= min_messages]
            # With min_messages messages, do the 10% / 30% / 50% prefixes still differ in size?
            prefix_sizes = {max(1, int(np.ceil(round(rho * min_messages, 9)))) for rho in (0.1, 0.3, 0.5)}
            rows.append({"dataset": dataset,
                         "min_messages": min_messages,
                         "removed": len(removed),
                         "removed_pct": 100 * len(removed) / len(group),
                         "removed_positive": int(removed["label"].sum()),
                         "removed_positive_pct": 100 * removed["label"].sum() / max(1, group["label"].sum()),
                         "kept": len(kept),
                         "kept_prevalence_pct": 100 * kept["label"].mean() if len(kept) else np.nan,
                         "distinct_prefix_sizes_at_min": len(prefix_sizes)})
    return pd.DataFrame(rows)


# (iv) --------------------------------------------------------------------------

def distinctive_terms(convs: list[Conversation], top_k: int = 30, max_features: int = 50000, leak_terms: tuple[str, ...] = ("decoy", "perverted", "justice", "pj")) -> pd.DataFrame:
    """Top TF-IDF terms per class, ranked by mean TF-IDF in the class minus the other class.

    Role tokens are removed first. ``possible_leak`` flags terms that look like
    source artifacts (names, placeholders, site words) rather than behavior.
    """
    if not convs:
        return pd.DataFrame()
    docs = [ROLE_RE.sub(" ", conversation_text(conv.messages, with_roles=False)) for conv in convs]
    labels = np.array([conv.label for conv in convs])
    if labels.min() == labels.max():
        return pd.DataFrame()
    # min_df drops rare typos and names, and the token pattern keeps placeholders such as <url>
    vectorizer = TfidfVectorizer(min_df=5 if len(docs) > 1000 else 2, max_features=max_features, token_pattern=r"(?u)<\w+>|\b\w\w+\b", sublinear_tf=True)
    tfidf = vectorizer.fit_transform(docs)
    vocab = np.array(vectorizer.get_feature_names_out())
    mean_grooming = np.asarray(tfidf[labels == 1].mean(axis=0)).ravel()
    mean_other = np.asarray(tfidf[labels == 0].mean(axis=0)).ravel()
    rows = []
    for label, difference in ((1, mean_grooming - mean_other), (0, mean_other - mean_grooming)):
        for rank, term_index in enumerate(np.argsort(-difference)[:top_k], 1):
            term = vocab[term_index]
            rows.append({"dataset": convs[0].dataset,
                         "class": CLASS_NAMES[label],
                         "rank": rank,
                         "term": term,
                         "mean_tfidf_class": (mean_grooming if label else mean_other)[term_index],
                         "mean_tfidf_other": (mean_other if label else mean_grooming)[term_index],
                         "difference": difference[term_index],
                         "possible_leak": term in leak_terms or term.startswith("<")})
    return pd.DataFrame(rows)


# Figures -----------------------------------------------------------------------

def plot_length(stats: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset, group in stats.groupby("dataset"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for col, (ax_hist, ax_box) in zip(("n_messages", "n_words"), (axes[:, 0], axes[:, 1])):
            length_per_class = [group.loc[group["label"] == label, col].clip(lower=1) for label in (0, 1)]
            # Log bins, because lengths span several orders of magnitude
            bins = np.logspace(0, np.log10(max(2, group[col].max())), 40)
            for lengths, label in zip(length_per_class, (0, 1)):
                ax_hist.hist(lengths, bins=bins, alpha=0.6, density=True, label=CLASS_NAMES[label])
            ax_hist.set_xscale("log")
            ax_hist.set_title(f"{col.replace('n_', '').capitalize()} per conversation, {dataset.upper()}")
            ax_hist.set_ylabel("density")
            ax_hist.legend()
            ax_box.boxplot(length_per_class, tick_labels=[CLASS_NAMES[0], CLASS_NAMES[1]], showfliers=False)
            ax_box.set_yscale("log")
            ax_box.set_ylabel(col.replace("n_", "").replace("_", " "))
        fig.tight_layout()
        fig.savefig(out_dir / f"length_{dataset}.png", dpi=300)
        plt.close(fig)


def plot_participants(participant_table: pd.DataFrame, out_dir: Path) -> None:
    for dataset, group in participant_table.groupby("dataset"):
        pct = group.pivot(index="participants", columns="class", values="pct_of_class").fillna(0)
        ax = pct.plot(kind="bar", figsize=(6, 4), rot=0)
        ax.set_ylabel("% of conversations in class")
        ax.set_title(f"Participants per conversation, {dataset.upper()}")
        plt.tight_layout()
        plt.savefig(out_dir / f"participants_{dataset}.png", dpi=300)
        plt.close()
