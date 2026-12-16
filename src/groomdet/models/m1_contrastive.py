"""M1, contrastive chat embeddings + linear SVM (Borj et al., 2023a).

1. A RoBERTa-base encoder is trained on individual messages with the
   supervised contrastive (SimCSE) loss. Each anchor message is paired with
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
    def __init__(self, model_name: str, max_length: int, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.max_length = max_length

    def _encode_batch(self, texts: list[str]):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
        return self.model(**batch).last_hidden_state[:, 0]  # [CLS] / <s> token, as in SimCSE

    def train(self, texts: list[str], labels: np.ndarray, *, lr: float, epochs: int, tau: float,
              batch_size: int, seed: int, max_steps: int | None = None) -> list[float]:
        torch = self.torch
        set_seed(seed)
        rng = np.random.default_rng(seed)
        messages_of_class = {label: np.flatnonzero(labels == label) for label in (0, 1)}
        if min(len(indices) for indices in messages_of_class.values()) < 2:
            raise ValueError("Need at least two messages per class to train the encoder")
        n_steps = math.ceil(len(texts) / batch_size) * epochs
        if max_steps is not None:
            n_steps = min(max_steps, n_steps)
        warmup_steps = max(1, int(0.1 * n_steps))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        # Linear warm-up over the first 10% of the steps, then linear decay to zero
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + 1) / warmup_steps) * max(0.0, (n_steps - step) / n_steps))
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.model.train()
        losses = []
        for step in range(n_steps):
            # Class-balanced batch with half grooming and half non-grooming anchors
            anchors = np.concatenate([rng.choice(messages_of_class[label], batch_size // 2) for label in (0, 1)])
            positives = np.array([self._other_same_class(anchor, labels, messages_of_class, rng)
                                  for anchor in anchors])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                anchor_emb = torch.nn.functional.normalize(
                    self._encode_batch([texts[i] for i in anchors]).float(), dim=-1)
                positive_emb = torch.nn.functional.normalize(
                    self._encode_batch([texts[i] for i in positives]).float(), dim=-1)
                logits = anchor_emb @ positive_emb.T / tau  # the diagonal holds the true pairs
                loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(anchors), device=self.device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if (step + 1) % 200 == 0 or step == n_steps - 1:
                log.info("encoder step %d/%d loss %.4f", step + 1, n_steps, np.mean(losses[-200:]))
        self.model.eval()
        return losses

    @staticmethod
    def _other_same_class(anchor, labels, messages_of_class, rng):
        """A random other message of the anchor's class (the anchor itself after 5 misses)."""
        candidates = messages_of_class[labels[anchor]]
        for _ in range(5):
            positive = rng.choice(candidates)
            if positive != anchor:
                return positive
        return anchor

    def embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        batches = []
        by_length = np.argsort([len(text) for text in texts])  # similar lengths per batch, less padding
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=self.device == "cuda"):
            for start in range(0, len(texts), batch_size):
                batch = [texts[i] for i in by_length[start:start + batch_size]]
                batches.append(self._encode_batch(batch).float().cpu().numpy())
        sorted_emb = np.concatenate(batches) if batches else np.zeros((0, self.model.config.hidden_size))
        embeddings = np.empty_like(sorted_emb)
        embeddings[by_length] = sorted_emb  # back to the input order
        return embeddings

    def save(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def pooled_embeddings(encoder: ContrastiveEncoder, convs: list[Conversation], rhos: list[float],
                      batch_size: int, chunk_messages: int) -> dict[float, np.ndarray]:
    """Mean + max pooled message embeddings for every prefix proportion at once.

    Every message is encoded only once, and prefixes reuse the same embeddings.
    Conversations are processed in chunks of about `chunk_messages` messages, and the
    message embeddings of a chunk are pooled and discarded before the next chunk.
    Peak memory therefore depends on the chunk size, not on the size of the set.
    """
    dim = encoder.model.config.hidden_size
    pooled = {rho: np.zeros((len(convs), 2 * dim), dtype=np.float32) for rho in rhos}
    chunk_start = 0
    while chunk_start < len(convs):
        # Take whole conversations until the chunk is full (always at least one)
        chunk_end, n_chunk_messages = chunk_start, 0
        while chunk_end < len(convs) and (chunk_end == chunk_start
                                          or n_chunk_messages + convs[chunk_end].n_messages <= chunk_messages):
            n_chunk_messages += convs[chunk_end].n_messages
            chunk_end += 1
        texts = [msg.text for conv in convs[chunk_start:chunk_end] for msg in conv.messages]
        message_emb = encoder.embed(texts, batch_size) if texts else np.zeros((0, dim), dtype=np.float32)
        first_message = 0
        for conv_index in range(chunk_start, chunk_end):
            conv = convs[conv_index]
            conv_emb = message_emb[first_message:first_message + conv.n_messages]
            first_message += conv.n_messages
            for rho in rhos:
                n_prefix = prefix_length(conv.n_messages, rho)
                pooled[rho][conv_index] = np.concatenate([conv_emb[:n_prefix].mean(axis=0),
                                                          conv_emb[:n_prefix].max(axis=0)])
        del message_emb, texts
        chunk_start = chunk_end
    return pooled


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
        """Every non-empty prefix message with the label of its conversation, at most
        ``max_messages_per_class`` per class (a random sample, so the encoder fits in time)."""
        texts, labels = [], []
        for conv in train:
            for msg in prefix_messages(conv, rho):
                if msg.text.strip():
                    texts.append(msg.text)
                    labels.append(conv.label)
        labels = np.array(labels)
        cap = self.cfg["max_messages_per_class"]
        if cap:
            rng = np.random.default_rng(self.seed)
            keep = np.concatenate([
                rng.choice(np.flatnonzero(labels == label), min(cap, (labels == label).sum()), replace=False)
                for label in (0, 1)])
            texts, labels = [texts[i] for i in keep], labels[keep]
        return texts, labels

    def _new_encoder(self, path: str | None = None) -> ContrastiveEncoder:
        return ContrastiveEncoder(path or self.cfg["encoder"], self.cfg["max_length"])

    def _train_encoder(self, train, rho_train, lr, epochs) -> ContrastiveEncoder:
        texts, labels = self._training_messages(train, rho_train)
        log.info("Training encoder on %d messages (%d grooming), lr=%g, epochs=%d",
                 len(texts), int(labels.sum()), lr, epochs)
        encoder = self._new_encoder()
        encoder.train(texts, labels, lr=lr, epochs=epochs, tau=self.cfg["tau"], batch_size=self.cfg["batch_size"],
                      seed=self.seed, max_steps=self.cfg["max_steps"])
        return encoder

    def embeddings(self, convs: list[Conversation], rho: float) -> np.ndarray:
        """Pooled embeddings with an in-memory cache keyed by the conversation set. All
        ``cache_rhos`` are pooled in the same pass, so the "same" regime encodes only once."""
        conv_set = hash(tuple(conv.conv_id for conv in convs))
        if (conv_set, rho) not in self._cache:
            rhos = sorted({rho, *self.cfg["cache_rhos"]})
            pooled = pooled_embeddings(self.encoder, convs, rhos, self.cfg["embed_batch_size"],
                                       self.cfg["embed_chunk_messages"])
            for pooled_rho, pooled_emb in pooled.items():
                self._cache[(conv_set, pooled_rho)] = pooled_emb
        return self._cache[(conv_set, rho)]

    # --- classifier --------------------------------------------------------
    def _features(self, convs, rho):
        return self.embeddings(convs, rho)

    def _fit_svm(self, X_train, y_train, X_val, y_val):
        """Fit one SVM per C and keep the one with the best validation PR-AUC.
        Returns (validation PR-AUC, C, fitted pipeline)."""
        best = (-1.0, None, None)
        for C in self.cfg["svm_C"]:
            # Median imputer, because a prefix without a valid time has NaN start time (M2).
            # class_weight="balanced" because grooming is the minority class.
            # max_iter raised from 1000, which does not converge on 1,536 standardized features.
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LinearSVC(C=C, class_weight="balanced", dual="auto", max_iter=20000,
                                          random_state=self.seed))
            clf.fit(X_train, y_train)
            val_pr_auc = pr_auc(y_val, clf.decision_function(X_val))
            log.info("  SVM C=%g val PR-AUC=%.4f", C, val_pr_auc)
            if val_pr_auc > best[0] or best[1] is None:
                best = (val_pr_auc, C, clf)
        return best

    def fit(self, train, val, rho_train):
        y_train = np.array([conv.label for conv in train])
        y_val = np.array([conv.label for conv in val])
        encoder_grid = ([(lr, epochs) for lr in self.cfg["lr"] for epochs in self.cfg["epochs"]]
                        if self.cfg["tune_encoder"] else [(self.cfg["default_lr"], self.cfg["default_epochs"])])
        best = None
        for lr, epochs in encoder_grid:
            self.encoder, self._cache = self._train_encoder(train, rho_train, lr, epochs), {}
            val_pr_auc, C, clf = self._fit_svm(self._features(train, rho_train), y_train,
                                               self._features(val, rho_train), y_val)
            if best is None or val_pr_auc > best[0]:
                best = (val_pr_auc, lr, epochs, C, clf, self.encoder, dict(self._cache))
        val_pr_auc, lr, epochs, C, self.clf, self.encoder, self._cache = best
        self.selected = {"lr": lr, "epochs": epochs, "C": C, "val_pr_auc": val_pr_auc}
        if self.workdir:
            self.encoder.save(Path(self.workdir) / "encoder")

    def predict(self, convs, rho):
        features = self._features(convs, rho)
        # Score in slices, because the scaler inside the pipeline makes a float64 copy of the features,
        # which for the full PAN12 test set would double the memory in one go.
        step = self.cfg["predict_chunk"]
        score = (np.concatenate([self.clf.decision_function(features[i:i + step])
                                 for i in range(0, len(features), step)])
                 if len(features) else np.zeros(0))
        return score, (score > 0).astype(int)  # the SVM decides at the margin, 0
