"""M1: contrastive chat embeddings + linear SVM (Borj et al., 2023a).

1. A RoBERTa-base encoder is trained on individual messages with the
   supervised contrastive loss of Eq. 2.4: each anchor message is paired with
   another message of the same class, and the other positives in the batch
   act as negatives.
2. The message embeddings of a prefix are combined with mean and max pooling.
3. A linear SVM (class-weighted) classifies the conversation. C is tuned on the
   validation set with PR-AUC.

Pooled conversation embeddings are cached per run so that M2 can reuse them.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ..data.schema import Conversation
from ..prefix import prefix_length, prefix_messages
from ..utils import get_device, get_logger, set_seed
from .base import BaseModel, pr_auc

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class ContrastiveEncoder:
    def __init__(self, model_name: str = "roberta-base", max_length: int = 64, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.max_length = max_length

    def _encode_batch(self, texts: list[str]):
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt").to(self.device)
        out = self.model(**enc).last_hidden_state[:, 0]  # [CLS] / <s> token, as in SimCSE
        return out

    def train(self, texts: list[str], labels: np.ndarray, *, lr: float, epochs: int, tau: float,
              batch_size: int, seed: int, max_steps: int | None = None) -> list[float]:
        torch = self.torch
        set_seed(seed)
        rng = np.random.default_rng(seed)
        idx_by_class = {k: np.flatnonzero(labels == k) for k in (0, 1)}
        if min(len(v) for v in idx_by_class.values()) < 2:
            raise ValueError("Need at least two messages per class to train the encoder")
        steps_per_epoch = math.ceil(len(texts) / batch_size)
        total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total))) * max(0.0, (total - s) / total))
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.model.train()
        losses = []
        half = batch_size // 2
        for step in range(total):
            # Class-balanced batch: half grooming, half non-grooming anchors
            anchors = np.concatenate([rng.choice(idx_by_class[k], half) for k in (0, 1)])
            positives = np.array([self._other_same_class(a, labels, idx_by_class, rng) for a in anchors])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                h = self._encode_batch([texts[i] for i in anchors])
                hp = self._encode_batch([texts[i] for i in positives])
                h = torch.nn.functional.normalize(h.float(), dim=-1)
                hp = torch.nn.functional.normalize(hp.float(), dim=-1)
                logits = h @ hp.T / tau                                    # Eq. 2.4
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.arange(len(anchors), device=self.device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if (step + 1) % 200 == 0 or step == total - 1:
                log.info("encoder step %d/%d loss %.4f", step + 1, total, np.mean(losses[-200:]))
        self.model.eval()
        return losses

    @staticmethod
    def _other_same_class(a, labels, idx_by_class, rng):
        pool = idx_by_class[labels[a]]
        for _ in range(5):
            p = rng.choice(pool)
            if p != a:
                return p
        return a

    def embed(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        out = []
        # Sort by length to reduce padding
        order = np.argsort([len(t) for t in texts])
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=self.device == "cuda"):
            for i in range(0, len(texts), batch_size):
                batch = [texts[j] for j in order[i:i + batch_size]]
                out.append(self._encode_batch(batch).float().cpu().numpy())
        emb = np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size))
        result = np.empty_like(emb)
        result[order] = emb
        return result

    def save(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def pooled_embeddings(encoder: ContrastiveEncoder, convs: list[Conversation], rhos: list[float],
                      batch_size: int = 256, chunk_messages: int = 50_000) -> dict[float, np.ndarray]:
    """Mean + max pooled message embeddings for every prefix proportion at once.

    Every message is encoded only once; prefixes reuse the same embeddings.
    Conversations are processed in chunks of about `chunk_messages` messages, and the
    message embeddings of a chunk are pooled and discarded before the next chunk.
    Peak memory therefore depends on the chunk size, not on the size of the test set
    (the earlier version kept every message embedding of the whole set in RAM, which
    was killed on the PAN12 test set).
    """
    dim = encoder.model.config.hidden_size
    out = {rho: np.zeros((len(convs), 2 * dim), dtype=np.float32) for rho in rhos}
    n, i = len(convs), 0
    while i < n:
        # take whole conversations until the chunk is full (always at least one)
        j, count = i, 0
        while j < n and (j == i or count + convs[j].n_messages <= chunk_messages):
            count += convs[j].n_messages
            j += 1
        texts = [m.text for c in convs[i:j] for m in c.messages]
        emb = encoder.embed(texts, batch_size) if texts else np.zeros((0, dim), dtype=np.float32)
        start = 0
        for idx in range(i, j):
            c = convs[idx]
            e = emb[start:start + c.n_messages]
            start += c.n_messages
            for rho in rhos:
                k = prefix_length(c.n_messages, rho)
                out[rho][idx] = np.concatenate([e[:k].mean(axis=0), e[:k].max(axis=0)])
        del emb, texts
        i = j
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ContrastiveSVM(BaseModel):
    name = "m1"

    def __init__(self, cfg, seed=42, workdir=None):
        super().__init__(cfg, seed, workdir)
        self.encoder: ContrastiveEncoder | None = None
        self._cache: dict[tuple[str, float], np.ndarray] = {}

    # --- encoder -----------------------------------------------------------
    def _training_messages(self, train: list[Conversation], rho: float):
        texts, labels = [], []
        for c in train:
            for m in prefix_messages(c, rho):
                if m.text.strip():
                    texts.append(m.text)
                    labels.append(c.label)
        labels = np.array(labels)
        cap = self.cfg.get("max_messages_per_class")
        if cap:
            rng = np.random.default_rng(self.seed)
            keep = np.concatenate([
                rng.choice(np.flatnonzero(labels == k), min(cap, (labels == k).sum()), replace=False)
                for k in (0, 1)])
            texts, labels = [texts[i] for i in keep], labels[keep]
        return texts, labels

    def _new_encoder(self, path: str | None = None) -> ContrastiveEncoder:
        return ContrastiveEncoder(path or self.cfg.get("encoder", "roberta-base"), self.cfg.get("max_length", 64))

    def _train_encoder(self, train, rho_train, lr, epochs) -> ContrastiveEncoder:
        texts, labels = self._training_messages(train, rho_train)
        log.info("Training encoder on %d messages (%d grooming), lr=%g, epochs=%d",
                 len(texts), int(labels.sum()), lr, epochs)
        enc = self._new_encoder()
        enc.train(texts, labels, lr=lr, epochs=epochs, tau=self.cfg.get("tau", 0.05),
                  batch_size=self.cfg.get("batch_size", 64), seed=self.seed,
                  max_steps=self.cfg.get("max_steps"))
        return enc

    def embeddings(self, convs: list[Conversation], rho: float) -> np.ndarray:
        """Pooled embeddings with an in-memory cache keyed by the conversation set."""
        key = (hash(tuple(c.conv_id for c in convs)), rho)
        if key not in self._cache:
            rhos = sorted({rho, *self.cfg.get("cache_rhos", [])})
            pooled = pooled_embeddings(self.encoder, convs, rhos, self.cfg.get("embed_batch_size", 256),
                                       self.cfg.get("embed_chunk_messages", 50_000))
            for r, arr in pooled.items():
                self._cache[(key[0], r)] = arr
        return self._cache[key]

    # --- classifier --------------------------------------------------------
    def _features(self, convs, rho):
        return self.embeddings(convs, rho)

    def _fit_svm(self, Xtr, ytr, Xva, yva):
        best = (-1.0, None, None)
        for C in self.cfg.get("svm_C", [0.1, 1, 10]):
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LinearSVC(C=C, class_weight="balanced", dual="auto", max_iter=20000,
                                          random_state=self.seed))
            clf.fit(Xtr, ytr)
            score = pr_auc(yva, clf.decision_function(Xva))
            log.info("  SVM C=%g val PR-AUC=%.4f", C, score)
            if score > best[0] or best[1] is None:
                best = (score, C, clf)
        return best

    def fit(self, train, val, rho_train):
        ytr = np.array([c.label for c in train])
        yva = np.array([c.label for c in val])
        grid = ([(lr, ep) for lr in self.cfg.get("lr", [1e-5, 2e-5]) for ep in self.cfg.get("epochs", [1, 2, 3])]
                if self.cfg.get("tune_encoder", False)
                else [(self.cfg.get("default_lr", 2e-5), self.cfg.get("default_epochs", 1))])
        best = None
        for lr, ep in grid:
            self.encoder, self._cache = self._train_encoder(train, rho_train, lr, ep), {}
            val_score, C, clf = self._fit_svm(self._features(train, rho_train), ytr,
                                              self._features(val, rho_train), yva)
            if best is None or val_score > best[0]:
                best = (val_score, lr, ep, C, clf, self.encoder, dict(self._cache))
        val_score, lr, ep, C, self.clf, self.encoder, self._cache = best
        self.selected = {"lr": lr, "epochs": ep, "C": C, "val_pr_auc": val_score}
        if self.workdir:
            self.encoder.save(Path(self.workdir) / "encoder")

    def predict(self, convs, rho):
        X = self._features(convs, rho)
        # Score in slices: the scaler inside the pipeline makes a float64 copy of X,
        # which for the full PAN12 test set would double the memory in one go.
        step = self.cfg.get("predict_chunk", 20_000)
        s = (np.concatenate([self.clf.decision_function(X[i:i + step]) for i in range(0, len(X), step)])
             if len(X) else np.zeros(0))
        return s, (s > 0).astype(int)
