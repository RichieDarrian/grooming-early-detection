"""M3: fine-tuned LLaMA 3.2 1B with a classification head (Hamm & McKeever, 2025).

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

meta-llama/Llama-3.2-1B is a gated model: accept the license on Hugging Face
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
        self.model_name = cfg.get("model_name", "meta-llama/Llama-3.2-1B")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"  # if anything is still too long, keep the latest text
        self.max_tokens = cfg.get("max_tokens", 2048)
        on_cuda = self.device == "cuda"
        self.use_bf16 = on_cuda and torch.cuda.is_bf16_supported()
        self.use_fp16_amp = on_cuda and not self.use_bf16   # e.g. Tesla T4
        self._embed_fn = self._load_memory_encoder(cfg.get("memory_encoder"))

    # --- input construction ----------------------------------------------------
    def _load_memory_encoder(self, path):
        if path and Path(path).exists():
            from .m1_contrastive import ContrastiveEncoder
            enc = ContrastiveEncoder(str(path))
            log.info("Memory selection uses the M1 encoder at %s", path)
            return lambda texts: enc.embed(texts, batch_size=128)
        log.info("Memory selection uses TF-IDF similarity (no M1 encoder given)")
        return None

    def build_input(self, c: Conversation, rho: float) -> str:
        msgs = prefix_messages(c, rho)
        lines = [message_line(m) for m in msgs]
        counts = [len(self.tokenizer(line, add_special_tokens=False)["input_ids"]) + 1 for line in lines]
        keep = select_messages([m.text for m in msgs], counts, self.max_tokens - 8, self._embed_fn,
                               self.cfg.get("recent_fraction", 0.5))
        return "\n".join(lines[i] for i in keep)

    def _encode(self, texts: list[str]):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_tokens,
                              return_tensors="pt")

    # --- model -------------------------------------------------------------------
    def _new_model(self):
        torch = self.torch
        from transformers import AutoModelForSequenceClassification

        use_lora = self.cfg.get("use_lora", True)
        if self.use_bf16:
            dtype = torch.bfloat16
        elif self.use_fp16_amp and use_lora:
            # T4: frozen base weights in float16 (half the memory, no per-step casts);
            # the trainable LoRA and head weights are moved to float32 below.
            dtype = torch.float16
        else:
            dtype = torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2, torch_dtype=dtype)
        model.config.pad_token_id = self.tokenizer.pad_token_id
        if self.cfg.get("use_lora", True):
            from peft import LoraConfig, TaskType, get_peft_model
            lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=self.cfg.get("lora_r", 16),
                              lora_alpha=self.cfg.get("lora_alpha", 32),
                              lora_dropout=self.cfg.get("lora_dropout", 0.05),
                              target_modules=self.cfg.get("lora_targets",
                                                          ["q_proj", "k_proj", "v_proj", "o_proj"]))
            model = get_peft_model(model, lcfg)
            if dtype == torch.float16:
                for p in model.parameters():
                    if p.requires_grad:
                        p.data = p.data.float()
        if self.cfg.get("gradient_checkpointing", True) and self.device == "cuda":
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        return model.to(self.device)

    def _lengths(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_tokens, add_special_tokens=True)
        return np.array([len(ids) for ids in enc["input_ids"]])

    @staticmethod
    def token_batches(lengths: np.ndarray, budget: int, rng=None, chunk: int = 512) -> list[np.ndarray]:
        """Group conversations of similar length so that (longest x count) <= budget tokens.

        Most conversations are much shorter than the 2,048-token limit, so this
        packs many short ones into one forward pass instead of one at a time.
        With ``rng`` the order is shuffled (training), otherwise sorted (scoring).
        """
        idx = rng.permutation(len(lengths)) if rng is not None else np.arange(len(lengths))
        groups = [idx[i:i + chunk] for i in range(0, len(idx), chunk)] if rng is not None else [idx]
        batches = []
        for g in groups:
            g = g[np.argsort(lengths[g], kind="stable")]
            cur, cur_max = [], 0
            for i in g:
                new_max = max(cur_max, int(lengths[i]))
                if cur and new_max * (len(cur) + 1) > budget:
                    batches.append(np.array(cur))
                    cur, new_max = [], int(lengths[i])
                cur.append(i)
                cur_max = new_max
            if cur:
                batches.append(np.array(cur))
        if rng is not None:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def _scores(self, model, texts: list[str]) -> np.ndarray:
        torch = self.torch
        model.eval()
        probs = np.zeros(len(texts))
        batches = self.token_batches(self._lengths(texts), self.cfg.get("eval_tokens_per_batch", 16384))
        with torch.no_grad():
            for idx in batches:
                enc = self._encode([texts[j] for j in idx]).to(self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16_amp):
                    logits = model(**enc).logits.float()
                probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return probs

    def _train_one(self, texts, y, val_texts, yva, lr, epochs):
        torch = self.torch
        set_seed(self.seed)
        model = self._new_model()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        eff = self.cfg.get("effective_batch", 16)          # conversations per optimizer update
        budget = self.cfg.get("train_tokens_per_batch", 8192)
        n_pos = max(1, int(y.sum()))
        weights = torch.tensor([len(y) / (2 * (len(y) - n_pos)), len(y) / (2 * n_pos)],
                               dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        lengths = self._lengths(texts)
        total_updates = max(1, int(np.ceil(len(texts) * epochs / eff)))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total_updates)))
            * max(0.0, (total_updates - s) / total_updates))
        rng = np.random.default_rng(self.seed)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16_amp)
        best = (-1.0, None, 0)
        for ep in range(1, epochs + 1):
            model.train()
            batches = self.token_batches(lengths, budget, rng)
            running, seen, pending = [], 0, 0
            for b, idx in enumerate(batches):
                enc = self._encode([texts[j] for j in idx]).to(self.device)
                labels = torch.tensor(y[idx], device=self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16_amp):
                    logits = model(**enc).logits.float()
                loss = loss_fn(logits, labels)
                scaler.scale(loss * len(idx) / eff).backward()
                running.append(loss.item())
                seen += len(idx)
                pending += len(idx)
                if pending >= eff or b == len(batches) - 1:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                if (b + 1) % 100 == 0:
                    log.info("epoch %d: %d/%d conversations, loss %.4f", ep, seen, len(texts),
                             np.mean(running[-100:]))
            val_score = pr_auc(yva, self._scores(model, val_texts))
            if self.device == "cuda":
                torch.cuda.empty_cache()  # scoring batches fragment memory before the next epoch
            log.info("epoch %d val PR-AUC %.4f", ep, val_score)
            if val_score > best[0]:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                         if not self.cfg.get("use_lora", True) or "lora" in k or "score" in k}
                best = (val_score, state, ep)
        model.load_state_dict(best[1], strict=False)
        return model, best[0], best[2]

    def _sample_train(self, train: list[Conversation]) -> list[Conversation]:
        """Optionally keep all positives and a random subset of negatives (compute limit)."""
        cap = self.cfg.get("max_train_conversations")
        if not cap or len(train) <= cap:
            return train
        rng = np.random.default_rng(self.seed)
        pos = [c for c in train if c.label == 1]
        neg = [c for c in train if c.label == 0]
        keep = rng.choice(len(neg), max(0, cap - len(pos)), replace=False)
        log.info("Training on %d positives and %d sampled negatives", len(pos), len(keep))
        return pos + [neg[i] for i in keep]

    def fit(self, train, val, rho_train):
        train = self._sample_train(train)
        texts = [self.build_input(c, rho_train) for c in train]
        y = np.array([c.label for c in train])
        val_texts = [self.build_input(c, rho_train) for c in val]
        yva = np.array([c.label for c in val])
        lrs = self.cfg.get("lr", [1e-5, 2e-5]) if self.cfg.get("tune_lr", False) else [self.cfg.get("default_lr", 2e-5)]
        best = None
        for lr in lrs:
            model, score, ep = self._train_one(texts, y, val_texts, yva, lr, self.cfg.get("max_epochs", 3))
            if best is None or score > best[1]:
                best = (model, score, lr, ep)  # the previous best is released here
            else:
                del model
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
        self.model, score, lr, ep = best
        self.selected = {"lr": lr, "best_epoch": ep, "val_pr_auc": score, "use_lora": self.cfg.get("use_lora", True)}
        if self.workdir:
            self.model.save_pretrained(Path(self.workdir) / "model")

    def predict(self, convs, rho):
        probs = self._scores(self.model, [self.build_input(c, rho) for c in convs])
        return probs, (probs >= 0.5).astype(int)

