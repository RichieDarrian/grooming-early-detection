"""B0, the BF-PSR baseline (Milon-Flores & Cordeiro, 2022), re-implemented on the
common schema so it runs on any prefix of PAN12 or PJZC.

Follows ``utils_functions.py`` of the public BF-PSR repository.
  * SoMaJo tokenizer (lower-case except emoticons), falls back to a regex
    tokenizer if SoMaJo is not installed
  * vocabulary = tokens seen at least 3 times in training
  * PSR++ weights from sublinear tf-idf, w = log2(1 + tfidf / |d|), summed per
    class, then normalized per class column and per term row
  * document vector = sum of term vectors / |d|
  * behavioral features, namely start time (HH, MM min-max scaled), number of
    participants, share of words of the five most active participants
  * optional lexicon features of the original (Depeche, emoticons, correctly
    spelled words, sexual-topic words, NRC) when ``lexicon_dir`` is given
  * classifier MLPClassifier(max_iter=600) with the original settings
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier

from ..data.preprocess import parse_minutes
from ..data.schema import Conversation, Message
from ..features.behavioral import word_shares
from ..prefix import prefix_messages
from ..utils import get_logger
from .base import BaseModel

log = get_logger(__name__)
_REGEX_TOKEN = re.compile(r"[<>]?[:;=8][\-o\*']?[\)\]\(\[dDpP/\\|@3]+|<3|\w+|[^\w\s]")


class Tokenizer:
    def __init__(self, use_somajo: bool = True):
        self.somajo = None
        self.emoticons_seen: set[str] = set()
        if use_somajo:
            try:
                from somajo import SoMaJo
                self.somajo = SoMaJo(language="en_PTB", split_camel_case=False, split_sentences=False)
            except ImportError:
                log.warning("SoMaJo not installed, using a regex tokenizer for B0")

    def __call__(self, text: str) -> list[str]:
        if not text.strip():
            return []
        if self.somajo is None:
            return [t.lower() for t in _REGEX_TOKEN.findall(text)]
        tokens = []
        for sentence in self.somajo.tokenize_text([text]):
            for token in sentence:
                if token.token_class in ("XML_entity", "XML_tag"):
                    continue
                if token.token_class == "emoticon":  # emoticons keep their case, ":D" is not ":d"
                    tokens.append(token.text)
                    self.emoticons_seen.add(token.text)
                else:
                    tokens.append(token.text.lower())
        return tokens


class PSRPlus:
    """Profile-specific representation with the BF-PSR modifications (2 profiles)."""

    def __init__(self, min_count: int = 3):
        self.min_count = min_count
        self.weights: dict[str, np.ndarray] = {}

    def fit(self, docs: list[list[str]], labels: np.ndarray) -> "PSRPlus":
        term_count = Counter(term for doc in docs for term in doc)
        vocab = {term for term, count in term_count.items() if count >= self.min_count}
        doc_freq = Counter(term for doc in docs for term in set(doc) if term in vocab)
        n_docs = len(docs)
        class_weight = {term: np.zeros(2) for term in vocab}  # column 0 = non-grooming, 1 = grooming
        for doc, label in zip(docs, labels):
            if not doc:
                continue
            for term, tf in Counter(doc).items():
                if term not in vocab:
                    continue
                tfidf = (1 + np.log(tf)) * (np.log(n_docs / doc_freq[term]) + 1)
                class_weight[term][int(label)] += np.log2(1 + tfidf / len(doc))
        terms = sorted(class_weight)
        weights = np.vstack([class_weight[term] for term in terms]) if terms else np.zeros((0, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = weights / weights.sum(axis=0, keepdims=True)  # per class (handles imbalance)
            weights = weights / weights.sum(axis=1, keepdims=True)  # per term (comparable across classes)
        self.weights = dict(zip(terms, np.nan_to_num(weights)))
        return self

    def transform(self, docs: list[list[str]]) -> np.ndarray:
        """Mean term vector of each document (2 columns, the non-grooming and the grooming profile)."""
        doc_vectors = np.zeros((len(docs), 2))
        for i, doc in enumerate(docs):
            for term in doc:
                term_weight = self.weights.get(term)
                if term_weight is not None:
                    doc_vectors[i] += term_weight
            if doc:
                doc_vectors[i] /= len(doc)
        return doc_vectors


class Lexicons:
    """Optional lexicon features of the original BF-PSR (needs its dataBase/ files)."""

    def __init__(self, lexicon_dir: str | Path):
        def load(name):
            with open(Path(lexicon_dir) / name, "rb") as f:
                return pickle.load(f)  # files from the public BF-PSR repository

        self.depeche = {}
        for word, emotion_scores in load("emotions_depeche.pkl").items():
            strongest = np.zeros(8)  # one-hot of the strongest emotion, as in the original
            strongest[int(np.argmax(emotion_scores))] = 1
            self.depeche[word] = strongest
        self.nrc = load("emotions_nrc.pkl")
        self.sexual = set(load("augmented_sexual_words.pkl"))
        try:
            from nltk.corpus import wordnet as wn
            self.english = set(wn.words())
        except Exception:  # noqa: BLE001
            log.warning("NLTK wordnet not available, correctly-spelled-words feature set to 0")
            self.english = set()

    def features(self, doc: list[str], emoticons: set[str]) -> np.ndarray:
        """Per-word rates. The emotion columns kept are those the original code uses."""
        n_words = max(1, len(doc))
        term_count = Counter(doc)
        depeche = sum((self.depeche.get(term, np.zeros(8)) * count for term, count in term_count.items()),
                      np.zeros(8))[[1, 2, 6, 7]]
        nrc = sum((np.asarray(self.nrc.get(term, np.zeros(10))) * count for term, count in term_count.items()),
                  np.zeros(10))[[0, 1, 4, 6, 7, 8]]
        n_emoticons = sum(count for term, count in term_count.items() if term in emoticons)
        n_correct_spelling = sum(count for term, count in term_count.items() if term in self.english)
        n_sexual = sum(count for term, count in term_count.items() if term in self.sexual)
        # Order of the original is depeche, emoticons, correct spelling, (time), sexual, nrc
        return np.concatenate([depeche / n_words, [n_emoticons / n_words, n_correct_spelling / n_words],
                               [n_sexual / n_words], nrc / n_words])


# Shared across model instances in one process, so the "same" regime does not
# re-tokenize every conversation for every rho.
_TOKEN_CACHE: dict[str, list[list[str]]] = {}
_TOKENIZERS: dict[bool, Tokenizer] = {}


def _get_tokenizer(use_somajo: bool) -> Tokenizer:
    if use_somajo not in _TOKENIZERS:
        _TOKENIZERS[use_somajo] = Tokenizer(use_somajo)
    return _TOKENIZERS[use_somajo]


class BFPSR(BaseModel):
    name = "b0"

    def __init__(self, cfg, seed=42, workdir=None):
        super().__init__(cfg, seed, workdir)
        self.tokenizer = _get_tokenizer(cfg["use_somajo"])
        self.psr = PSRPlus(cfg["min_count"])
        self.lexicons = Lexicons(cfg["lexicon_dir"]) if cfg.get("lexicon_dir") else None

    def _message_tokens(self, conv: Conversation) -> list[list[str]]:
        if conv.conv_id not in _TOKEN_CACHE:
            _TOKEN_CACHE[conv.conv_id] = [self.tokenizer(msg.text) for msg in conv.messages]
        return _TOKEN_CACHE[conv.conv_id]

    def _doc(self, conv: Conversation, rho: float) -> list[str]:
        """All tokens of the prefix as one document."""
        n_prefix = len(prefix_messages(conv, rho))
        return [token for msg_tokens in self._message_tokens(conv)[:n_prefix] for token in msg_tokens]

    @staticmethod
    def _start_hour_minute(prefix: list[Message]) -> np.ndarray:
        for msg in prefix:
            minutes = parse_minutes(msg.time)
            if minutes is not None:
                return np.array([minutes // 60, minutes % 60])
        return np.array([np.nan, np.nan])

    def _features(self, convs: list[Conversation], rho: float, fit: bool = False) -> np.ndarray:
        """Feature matrix in the column order of the original code. With ``fit`` the time
        scaling (min-max) and the fill value for missing times (median) are learned."""
        docs = [self._doc(conv, rho) for conv in convs]
        prefixes = [prefix_messages(conv, rho) for conv in convs]
        start_times = np.vstack([self._start_hour_minute(prefix) for prefix in prefixes])
        if fit:
            self.time_min, self.time_max = np.nanmin(start_times), np.nanmax(start_times)
            self.time_fill = np.nanmedian(start_times, axis=0)
        start_times = np.where(np.isnan(start_times), self.time_fill, start_times)
        start_times = (start_times - self.time_min) / max(1e-9, self.time_max - self.time_min)
        n_participants = np.array([[len({msg.author for msg in prefix})] for prefix in prefixes], dtype=float)
        shares = np.vstack([word_shares(prefix) for prefix in prefixes])
        blocks = [self.psr.transform(docs), n_participants, shares]
        if self.lexicons is not None:
            lexicon = np.vstack([self.lexicons.features(doc, self.tokenizer.emoticons_seen) for doc in docs])
            blocks += [lexicon[:, :6], start_times, lexicon[:, 6:]]
        else:
            blocks.append(start_times)
        return np.hstack(blocks)

    def fit(self, train, val, rho_train):
        labels = np.array([conv.label for conv in train])
        self.psr.fit([self._doc(conv, rho_train) for conv in train], labels)
        features = self._features(train, rho_train, fit=True)
        # Default MLP of the original (one hidden layer of 100), only max_iter raised to converge
        self.clf = MLPClassifier(random_state=self.seed, max_iter=self.cfg["max_iter"]).fit(features, labels)
        self.selected = {"vocabulary": len(self.psr.weights), "n_features": features.shape[1],
                         "lexicon_features": self.lexicons is not None}

    def predict(self, convs, rho):
        features = self._features(convs, rho)
        return self.clf.predict_proba(features)[:, 1], self.clf.predict(features)
