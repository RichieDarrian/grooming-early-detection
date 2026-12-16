"""M3, a fine-tuned LLaMA 3.2 1B with a classification head (Hamm & McKeever, 2025).

* Input = prefix messages as "[A] text" lines. When the prefix is longer than
  ``max_tokens`` (2,048), messages are selected with the memory method of
  D. Kim et al. (2025), using the M1 encoder for similarity when available.
* Class-weighted cross-entropy handles the imbalance.
* The checkpoint of the epoch with the best validation PR-AUC is kept, so the
  epoch setting (2 to 3) is tuned on validation. The learning-rate grid runs
  only when ``tune_lr`` is true.
* ``use_lora`` (default true) trains LoRA adapters plus the classification
  head, which fits a 1B model on a 16 GB GPU. On GPUs without bfloat16
  (e.g. the Kaggle / Colab T4) the frozen base weights are float16, the
  trainable weights float32, and training uses a gradient scaler. Set it to false for full
  fine-tuning on a larger GPU.

meta-llama/Llama-3.2-1B is a gated model, so accept the license on Hugging Face
and run ``huggingface-cli login`` first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.preprocess import message_line
from ..data.schema import Conversation
from ..features.memory_input import select_messages
from ..prefix import prefix_messages
from ..utils import get_device, get_logger, set_seed
from .base import BaseModel, pr_auc

log = get_logger(__name__)


class LlamaClassifier(BaseModel):
    name = "m3"

    def __init__(self, cfg, seed=42, workdir=None):
        super().__init__(cfg, seed, workdir)
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = get_device()
        self.model_name = cfg["model_name"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"  # if anything is still too long, keep the latest text
        self.max_tokens = cfg["max_tokens"]
        on_cuda = self.device == "cuda"
        self.use_bf16 = on_cuda and torch.cuda.is_bf16_supported()
        self.use_fp16_amp = on_cuda and not self.use_bf16   # e.g. Tesla T4
        self._embed_fn = self._load_memory_encoder(cfg["memory_encoder"])

    # --- input construction ----------------------------------------------------
    def _load_memory_encoder(self, path):
        if path and Path(path).exists():
            from .m1_contrastive import ContrastiveEncoder
            encoder = ContrastiveEncoder(str(path), max_length=64)  # the message length M1 was trained on
            log.info("Memory selection uses the M1 encoder at %s", path)
            return lambda texts: encoder.embed(texts, batch_size=128)
        log.info("Memory selection uses TF-IDF similarity (no M1 encoder given)")
        return None

    def build_input(self, conv: Conversation, rho: float) -> str:
        """Prefix lines that fit in ``max_tokens`` (8 tokens kept free for special tokens)."""
        prefix = prefix_messages(conv, rho)
        lines = [message_line(msg) for msg in prefix]
        # +1 token per line for the newline that joins them
        token_counts = [len(self.tokenizer(line, add_special_tokens=False)["input_ids"]) + 1 for line in lines]
        keep = select_messages([msg.text for msg in prefix], token_counts, self.max_tokens - 8, self._embed_fn,
                               self.cfg["recent_fraction"])
        return "\n".join(lines[i] for i in keep)

    def _encode(self, texts: list[str]):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_tokens,
                              return_tensors="pt")

    # --- model -------------------------------------------------------------------
    def _new_model(self):
        torch = self.torch
        from transformers import AutoModelForSequenceClassification

        use_lora = self.cfg["use_lora"]
        if self.use_bf16:
            dtype = torch.bfloat16
        elif self.use_fp16_amp and use_lora:
            # On a T4 the frozen base weights are float16 (half the memory, no per-step casts), and
            # the trainable LoRA and head weights are moved to float32 below.
            dtype = torch.float16
        else:
            dtype = torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2, torch_dtype=dtype)
        model.config.pad_token_id = self.tokenizer.pad_token_id
        if use_lora:
            from peft import LoraConfig, TaskType, get_peft_model
            lora_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=self.cfg["lora_r"],
                                     lora_alpha=self.cfg["lora_alpha"], lora_dropout=self.cfg["lora_dropout"],
                                     target_modules=self.cfg["lora_targets"])
            model = get_peft_model(model, lora_config)
            if dtype == torch.float16:
                for param in model.parameters():
                    if param.requires_grad:
                        param.data = param.data.float()
        if self.cfg["gradient_checkpointing"] and self.device == "cuda":
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        return model.to(self.device)

    def _lengths(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(texts, truncation=True, max_length=self.max_tokens)
        return np.array([len(ids) for ids in encoded["input_ids"]])

    @staticmethod
    def token_batches(lengths: np.ndarray, budget: int, rng=None, chunk: int = 512) -> list[np.ndarray]:
        """Group conversations of similar length so that (longest x count) <= budget tokens.

        Most conversations are much shorter than the 2,048-token limit, so this
        packs many short ones into one forward pass instead of one at a time.
        With ``rng`` the order is shuffled (training), otherwise sorted (scoring).
        """
        order = rng.permutation(len(lengths)) if rng is not None else np.arange(len(lengths))
        # Training sorts within random chunks of 512, so batches still differ between epochs
        groups = [order[i:i + chunk] for i in range(0, len(order), chunk)] if rng is not None else [order]
        batches = []
        for group in groups:
            group = group[np.argsort(lengths[group], kind="stable")]
            batch, batch_max = [], 0
            for i in group:
                new_max = max(batch_max, int(lengths[i]))
                if batch and new_max * (len(batch) + 1) > budget:
                    batches.append(np.array(batch))
                    batch, new_max = [], int(lengths[i])
                batch.append(i)
                batch_max = new_max
            if batch:
                batches.append(np.array(batch))
        if rng is not None:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def _scores(self, model, texts: list[str]) -> np.ndarray:
        torch = self.torch
        model.eval()
        probs = np.zeros(len(texts))
        with torch.no_grad():
            for batch in self.token_batches(self._lengths(texts), self.cfg["eval_tokens_per_batch"]):
                inputs = self._encode([texts[i] for i in batch]).to(self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16_amp):
                    logits = model(**inputs).logits.float()
                probs[batch] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return probs

    def _train_one(self, texts, y, val_texts, y_val, lr, epochs):
        """Train one model and return (model, val PR-AUC, epoch) at its best epoch."""
        torch = self.torch
        set_seed(self.seed)
        model = self._new_model()
        trainable = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)  # no decay on the small LoRA weights
        effective_batch = self.cfg["effective_batch"]  # conversations per optimizer update
        n_pos = max(1, int(y.sum()))
        # Balanced class weights n / (2 * n_class), so both classes count equally in the loss
        class_weights = torch.tensor([len(y) / (2 * (len(y) - n_pos)), len(y) / (2 * n_pos)],
                                     dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
        lengths = self._lengths(texts)
        n_updates = max(1, int(np.ceil(len(texts) * epochs / effective_batch)))
        warmup_updates = max(1, int(0.05 * n_updates))
        # Linear warm-up over the first 5% of the updates, then linear decay to zero
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda update: min(1.0, (update + 1) / warmup_updates)
            * max(0.0, (n_updates - update) / n_updates))
        rng = np.random.default_rng(self.seed)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16_amp)
        best = (-1.0, None, 0)
        for epoch in range(1, epochs + 1):
            model.train()
            batches = self.token_batches(lengths, self.cfg["train_tokens_per_batch"], rng)
            losses, n_seen, n_accumulated = [], 0, 0
            for batch_number, batch in enumerate(batches, 1):
                inputs = self._encode([texts[i] for i in batch]).to(self.device)
                labels = torch.tensor(y[batch], device=self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16_amp):
                    logits = model(**inputs).logits.float()
                loss = loss_fn(logits, labels)
                # Batches differ in size, so each one is weighted by its share of the update
                scaler.scale(loss * len(batch) / effective_batch).backward()
                losses.append(loss.item())
                n_seen += len(batch)
                n_accumulated += len(batch)
                if n_accumulated >= effective_batch or batch_number == len(batches):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    n_accumulated = 0
                if batch_number % 100 == 0:
                    log.info("epoch %d, %d/%d conversations, loss %.4f", epoch, n_seen, len(texts),
                             np.mean(losses[-100:]))
            val_pr_auc = pr_auc(y_val, self._scores(model, val_texts))
            if self.device == "cuda":
                torch.cuda.empty_cache()  # scoring batches fragment memory before the next epoch
            log.info("epoch %d val PR-AUC %.4f", epoch, val_pr_auc)
            if val_pr_auc > best[0]:
                # With LoRA only the adapters and the head ("score") change, so only they are kept
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                              if not self.cfg["use_lora"] or "lora" in name or "score" in name}
                best = (val_pr_auc, best_state, epoch)
        model.load_state_dict(best[1], strict=False)
        return model, best[0], best[2]

    def _sample_train(self, train: list[Conversation]) -> list[Conversation]:
        """Optionally keep all positives and a random subset of negatives (compute limit)."""
        cap = self.cfg["max_train_conversations"]
        if not cap or len(train) <= cap:
            return train
        rng = np.random.default_rng(self.seed)
        positives = [conv for conv in train if conv.label == 1]
        negatives = [conv for conv in train if conv.label == 0]
        keep = rng.choice(len(negatives), max(0, cap - len(positives)), replace=False)
        log.info("Training on %d positives and %d sampled negatives", len(positives), len(keep))
        return positives + [negatives[i] for i in keep]

    def fit(self, train, val, rho_train):
        train = self._sample_train(train)
        texts = [self.build_input(conv, rho_train) for conv in train]
        y = np.array([conv.label for conv in train])
        val_texts = [self.build_input(conv, rho_train) for conv in val]
        y_val = np.array([conv.label for conv in val])
        lrs = self.cfg["lr"] if self.cfg["tune_lr"] else [self.cfg["default_lr"]]
        best = None
        for lr in lrs:
            model, val_pr_auc, epoch = self._train_one(texts, y, val_texts, y_val, lr, self.cfg["max_epochs"])
            if best is None or val_pr_auc > best[1]:
                best = (model, val_pr_auc, lr, epoch)  # the previous best is released here
            else:
                del model
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
        self.model, val_pr_auc, lr, epoch = best
        self.selected = {"lr": lr, "best_epoch": epoch, "val_pr_auc": val_pr_auc, "use_lora": self.cfg["use_lora"]}
        if self.workdir:
            self.model.save_pretrained(Path(self.workdir) / "model")

    def predict(self, convs, rho):
        probs = self._scores(self.model, [self.build_input(conv, rho) for conv in convs])
        return probs, (probs >= 0.5).astype(int)

