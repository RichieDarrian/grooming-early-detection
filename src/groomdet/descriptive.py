"""Descriptive layer (Section 3.5, Table 3.2).

Only aggregated statistics are produced. No raw messages are written to any
table or figure.

(i)   label distribution and prevalence per dataset and split
(ii)  conversation length in messages and words, per class
(iii) number of participants and turn-taking balance
(iv)  most distinctive terms per class (TF-IDF), with a leakage flag
Plus: how many conversations a minimum-length filter would remove, to help
choose ``min_messages`` (Section 3.4).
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
    for c in convs:
        counts = Counter(m.author for m in c.messages)
        words = Counter()
        for m in c.messages:
            words[m.author] += len(m.text.split())
        n_part = len(participants(c.messages))
        total_msgs = max(1, c.n_messages)
        top_share = max(counts.values()) / total_msgs if counts else np.nan
        # Turn-taking balance: 1 = perfectly even, 0 = one person sends everything
        if n_part > 1:
            shares = np.array(list(counts.values())) / total_msgs
            entropy = -(shares * np.log(shares)).sum() / np.log(n_part)
        else:
            entropy = 0.0
        switches = sum(a.author != b.author for a, b in zip(c.messages, c.messages[1:]))
        rows.append({
            "conv_id": c.conv_id,
            "dataset": c.dataset,
            "source": c.source,
            "split": c.split,
            "label": c.label,
            "class": CLASS_NAMES[c.label],
            "n_messages": c.n_messages,
            "n_words": conversation_words(c.messages),
            "n_participants": n_part,
            "top_sender_share": top_share,
            "turn_balance": entropy,
            "speaker_switch_rate": switches / max(1, c.n_messages - 1),
        })
    return pd.DataFrame(rows)


# (i) ---------------------------------------------------------------------------

def label_distribution(stats: pd.DataFrame) -> pd.DataFrame:
    group = ["dataset", "split"] if stats["split"].notna().any() else ["dataset"]
    out = (stats.groupby(group + ["source"], dropna=False)["label"]
           .agg(conversations="size", positive="sum").reset_index())
    total = (stats.groupby(group, dropna=False)["label"]
             .agg(conversations="size", positive="sum").reset_index())
    total["source"] = "ALL"
    out = pd.concat([out, total], ignore_index=True)
    out["prevalence_pct"] = 100 * out["positive"] / out["conversations"]
    return out.sort_values(group + ["source"]).reset_index(drop=True)


# (ii) and (iii) ----------------------------------------------------------------

def per_class_summary(stats: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for (ds, cls), g in stats.groupby(["dataset", "class"]):
        for col in columns:
            x = g[col].dropna()
            rows.append({
                "dataset": ds, "class": cls, "variable": col, "n": len(x),
                "mean": x.mean(), "median": x.median(),
                "q1": x.quantile(0.25), "q3": x.quantile(0.75), "iqr": x.quantile(0.75) - x.quantile(0.25),
                "min": x.min(), "max": x.max(),
            })
    return pd.DataFrame(rows)


def participant_distribution(stats: pd.DataFrame) -> pd.DataFrame:
    s = stats.assign(participants=stats["n_participants"].clip(upper=5).astype(int).astype(str)
                     .replace({"5": "5+"}))
    tab = (s.groupby(["dataset", "class", "participants"]).size()
           .rename("conversations").reset_index())
    tab["pct_of_class"] = 100 * tab["conversations"] / tab.groupby(["dataset", "class"])["conversations"].transform("sum")
    return tab


def length_filter_candidates(stats: pd.DataFrame, thresholds=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20)) -> pd.DataFrame:
    """How many conversations (per class) each minimum-length threshold would remove."""
    rows = []
    for ds, g in stats.groupby("dataset"):
        for t in thresholds:
            removed = g[g["n_messages"] < t]
            kept = g[g["n_messages"] >= t]
            rows.append({
                "dataset": ds, "min_messages": t,
                "removed": len(removed), "removed_pct": 100 * len(removed) / len(g),
                "removed_positive": int(removed["label"].sum()),
                "removed_positive_pct": 100 * removed["label"].sum() / max(1, g["label"].sum()),
                "kept": len(kept), "kept_prevalence_pct": 100 * kept["label"].mean() if len(kept) else np.nan,
                # with t messages, do the 10% / 30% / 50% prefixes differ in size?
                "distinct_prefix_sizes_at_min": len({max(1, int(np.ceil(round(r * t, 9)))) for r in (0.1, 0.3, 0.5)}),
            })
    return pd.DataFrame(rows)


# (iv) --------------------------------------------------------------------------

def distinctive_terms(convs: list[Conversation], top_k: int = 30, max_features: int = 50000,
                      leak_terms: tuple[str, ...] = ("decoy", "perverted", "justice", "pj")) -> pd.DataFrame:
    """Top TF-IDF terms per class: mean TF-IDF in the class minus the other class.

    Role tokens are removed first. ``possible_leak`` flags terms that look like
    source artifacts (names, placeholders, site words) rather than behavior.
    """
    if not convs:
        return pd.DataFrame()
    docs = [ROLE_RE.sub(" ", conversation_text(c.messages, with_roles=False)) for c in convs]
    y = np.array([c.label for c in convs])
    if y.min() == y.max():
        return pd.DataFrame()
    vec = TfidfVectorizer(min_df=5 if len(docs) > 1000 else 2, max_features=max_features,
                          token_pattern=r"(?u)<\w+>|\b\w\w+\b", sublinear_tf=True)
    X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())
    mean_pos = np.asarray(X[y == 1].mean(axis=0)).ravel()
    mean_neg = np.asarray(X[y == 0].mean(axis=0)).ravel()
    rows = []
    for label, diff in ((1, mean_pos - mean_neg), (0, mean_neg - mean_pos)):
        for rank, idx in enumerate(np.argsort(-diff)[:top_k], 1):
            term = vocab[idx]
            rows.append({
                "dataset": convs[0].dataset, "class": CLASS_NAMES[label], "rank": rank, "term": term,
                "mean_tfidf_class": (mean_pos if label else mean_neg)[idx],
                "mean_tfidf_other": (mean_neg if label else mean_pos)[idx],
                "difference": diff[idx],
                "possible_leak": term in leak_terms or term.startswith("<"),
            })
    return pd.DataFrame(rows)


# Figures -----------------------------------------------------------------------

def plot_length(stats: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, g in stats.groupby("dataset"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for col, (ax_h, ax_b) in zip(("n_messages", "n_words"), (axes[:, 0], axes[:, 1])):
            data = [g.loc[g["label"] == k, col].clip(lower=1) for k in (0, 1)]
            bins = np.logspace(0, np.log10(max(2, g[col].max())), 40)
            for d, k in zip(data, (0, 1)):
                ax_h.hist(d, bins=bins, alpha=0.6, density=True, label=CLASS_NAMES[k])
            ax_h.set_xscale("log")
            ax_h.set_title(f"{ds.upper()}: {col.replace('n_', '')} per conversation")
            ax_h.set_ylabel("density")
            ax_h.legend()
            ax_b.boxplot(data, tick_labels=[CLASS_NAMES[0], CLASS_NAMES[1]], showfliers=False)
            ax_b.set_yscale("log")
            ax_b.set_ylabel(col.replace("n_", "").replace("_", " "))
        fig.tight_layout()
        fig.savefig(out_dir / f"length_{ds}.png", dpi=300)
        plt.close(fig)


def plot_participants(part: pd.DataFrame, out_dir: Path) -> None:
    for ds, g in part.groupby("dataset"):
        pivot = g.pivot(index="participants", columns="class", values="pct_of_class").fillna(0)
        ax = pivot.plot(kind="bar", figsize=(6, 4), rot=0)
        ax.set_ylabel("% of conversations in class")
        ax.set_title(f"{ds.upper()}: participants per conversation")
        plt.tight_layout()
        plt.savefig(out_dir / f"participants_{ds}.png", dpi=300)
        plt.close()
