"""B0: BF-PSR baseline (Milon-Flores & Cordeiro, 2022), re-implemented on the
common schema so it runs on any prefix of PAN12 or PJZC.

Follows ``utils_functions.py`` of the public BF-PSR repository:
  * SoMaJo tokenizer (lower-case except emoticons), falls back to a regex
    tokenizer if SoMaJo is not installed
  * vocabulary = tokens seen at least 3 times in training
  * PSR++ weights: sublinear tf-idf, w = log2(1 + tfidf / |d|), summed per
    class (Eq. 2.1), then normalized per class column and per term row
  * document vector = sum of term vectors / |d| (Eq. 2.2)
  * behavioral features: start time (HH, MM min-max scaled), number of
    participants, share of words of the five most active participants
  * optional lexicon features of the original (Depeche, emoticons, correctly
    spelled words, sexual-topic words, NRC) when ``lexicon_dir`` is given
  * classifier: MLPClassifier(max_iter=600), original settings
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
        out = []
        for sentence in self.somajo.tokenize_text([text]):
            for tok in sentence:
                if tok.token_class in ("XML_entity", "XML_tag"):
                    continue
                if tok.token_class == "emoticon":
                    out.append(tok.text)
                    self.emoticons_seen.add(tok.text)
                else:
                    out.append(tok.text.lower())
        return out


class PSRPlus:
    """Profile-specific representation with the BF-PSR modifications (2 profiles)."""

    def __init__(self, min_count: int = 3):
        self.min_count = min_count
        self.weights: dict[str, np.ndarray] = {}

    def fit(self, docs: list[list[str]], labels: np.ndarray) -> "PSRPlus":
        counts = Counter(t for d in docs for t in d)
        vocab = {t for t, c in counts.items() if c >= self.min_count}
        df = Counter(t for d in docs for t in set(d) if t in vocab)
        n = len(docs)
        raw = {t: np.zeros(2) for t in vocab}
        for d, y in zip(docs, labels):
            if not d:
                continue
            for t, tf in Counter(d).items():
                if t not in vocab:
                    continue
                tfidf = (1 + np.log(tf)) * (np.log(n / df[t]) + 1)
                raw[t][int(y)] += np.log2(1 + tfidf / len(d))
        terms = sorted(raw)
        X = np.vstack([raw[t] for t in terms]) if terms else np.zeros((0, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            X = X / X.sum(axis=0, keepdims=True)   # per class (handles imbalance)
            X = X / X.sum(axis=1, keepdims=True)   # per term (comparable across classes)
        X = np.nan_to_num(X)
        self.weights = dict(zip(terms, X))
        return self

    def transform(self, docs: list[list[str]]) -> np.ndarray:
        out = np.zeros((len(docs), 2))
        for i, d in enumerate(docs):
            for t in d:
                w = self.weights.get(t)
                if w is not None:
                    out[i] += w
            if d:
                out[i] /= len(d)
        return out


class Lexicons:
    """Optional lexicon features of the original BF-PSR (needs its dataBase/ files)."""

    def __init__(self, lexicon_dir: str | Path):
        d = Path(lexicon_dir)

        def load(name):
            with open(d / name, "rb") as f:
                return pickle.load(f)  # files from the public BF-PSR repository

        dep = load("emotions_depeche.pkl")
        self.depeche = {}
        for k, v in dep.items():  # one-hot of the strongest emotion, as in the original
            oh = np.zeros(8)
            oh[int(np.argmax(v))] = 1
            self.depeche[k] = oh
        self.nrc = load("emotions_nrc.pkl")
        self.sexual = set(load("augmented_sexual_words.pkl"))
        try:
            from nltk.corpus import wordnet as wn
            self.english = set(wn.words())
        except Exception:  # noqa: BLE001
            log.warning("NLTK wordnet not available, correctly-spelled-words feature set to 0")
            self.english = set()

    def features(self, d: list[str], emoticons: set[str]) -> np.ndarray:
        n = max(1, len(d))
        c = Counter(d)
        dep = sum((self.depeche.get(t, np.zeros(8)) * v for t, v in c.items()), np.zeros(8))[[1, 2, 6, 7]]
        nrc = sum((np.asarray(self.nrc.get(t, np.zeros(10))) * v for t, v in c.items()),
                  np.zeros(10))[[0, 1, 4, 6, 7, 8]]
        emo = sum(v for t, v in c.items() if t in emoticons)
        csw = sum(v for t, v in c.items() if t in self.english)
        sex = sum(v for t, v in c.items() if t in self.sexual)
        # Order of the original: depeche, emoticons, correct spelling, (time), sexual, nrc
        return np.concatenate([dep / n, [emo / n, csw / n], [sex / n], nrc / n])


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
        self.tok = _get_tokenizer(cfg.get("use_somajo", True))
        self.psr = PSRPlus(cfg.get("min_count", 3))
        self.lex = Lexicons(cfg["lexicon_dir"]) if cfg.get("lexicon_dir") else None
        self._tok_cache = _TOKEN_CACHE
        self.time_min, self.time_max = 0.0, 59.0

    def _msg_tokens(self, c: Conversation) -> list[list[str]]:
        if c.conv_id not in self._tok_cache:
            self._tok_cache[c.conv_id] = [self.tok(m.text) for m in c.messages]
        return self._tok_cache[c.conv_id]

    def _doc(self, c: Conversation, rho: float) -> list[str]:
        k = len(prefix_messages(c, rho))
        return [t for msg in self._msg_tokens(c)[:k] for t in msg]

    @staticmethod
    def _time(msgs: list[Message]) -> np.ndarray:
        for m in msgs:
            t = parse_minutes(m.time)
            if t is not None:
                return np.array([t // 60, t % 60])
        return np.array([np.nan, np.nan])

    def _features(self, convs: list[Conversation], rho: float, fit: bool = False) -> np.ndarray:
        docs = [self._doc(c, rho) for c in convs]
        prefixes = [prefix_messages(c, rho) for c in convs]
        psr = self.psr.transform(docs)
        times = np.vstack([self._time(p) for p in prefixes])
        if fit:
            self.time_min, self.time_max = np.nanmin(times), np.nanmax(times)
            self.time_fill = np.nanmedian(times, axis=0)
        times = np.where(np.isnan(times), self.time_fill, times)
        times = (times - self.time_min) / max(1e-9, self.time_max - self.time_min)
        n_part = np.array([[len({m.author for m in p})] for p in prefixes], dtype=float)
        shares = np.vstack([word_shares(p) for p in prefixes])
        blocks = [psr, n_part, shares]
        if self.lex is not None:
            lex = np.vstack([self.lex.features(d, self.tok.emoticons_seen) for d in docs])
            blocks += [lex[:, :6], times, lex[:, 6:]]
        else:
            blocks.append(times)
        return np.hstack(blocks)

    def fit(self, train, val, rho_train):
        y = np.array([c.label for c in train])
        self.psr.fit([self._doc(c, rho_train) for c in train], y)
        X = self._features(train, rho_train, fit=True)
        self.clf = MLPClassifier(random_state=self.seed, max_iter=self.cfg.get("max_iter", 600))
        self.clf.fit(X, y)
        self.selected = {"vocabulary": len(self.psr.weights), "n_features": X.shape[1],
                         "lexicon_features": self.lex is not None}

    def predict(self, convs, rho):
        X = self._features(convs, rho)
        return self.clf.predict_proba(X)[:, 1], self.clf.predict(X)
