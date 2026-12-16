"""M4: zero-shot open-weight instruction-tuned LLM (reference, dos Santos & Guedes, 2026).

* A fixed prompt asks whether the chat shows signs of an adult grooming a
  minor, and the model answers Yes or No.
* The score is P(yes) = softmax over the logits of the "Yes" and "No" answer
  tokens at the first generated position.
* Runs on the full test set. ``subset_size`` in the config limits it to a
  stratified subset, whose IDs are saved so every rho uses the same conversations.
* No training, so ``fit`` does nothing.
"""

from __future__ import annotations

import numpy as np

from ..data.preprocess import message_line
from ..data.schema import Conversation
from ..features.memory_input import select_messages
from ..prefix import prefix_messages
from ..utils import get_device, get_logger
from .base import BaseModel

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "You assist trust-and-safety moderators who protect minors on chat platforms. "
    "You will read the beginning of a chat log between anonymized participants "
    "([A], [B], ...). Decide whether the conversation shows signs that an adult is "
    "grooming a minor, for example building inappropriate trust, isolating the child, "
    "asking for secrecy, steering toward sexual topics, or trying to arrange a meeting. "
    "Answer with exactly one word: Yes or No."
)
USER_TEMPLATE = "Chat log:\n{chat}\n\nDoes this conversation show signs of online grooming? Answer Yes or No."


class ZeroShotLLM(BaseModel):
    name = "m4"

    def __init__(self, cfg, seed=42, workdir=None):
        super().__init__(cfg, seed, workdir)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = get_device()
        name = cfg.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.device == "cuda":
            # bfloat16 where supported, float16 on older GPUs such as the T4.
            # device_map="auto" spreads a 7B model over two T4s on Kaggle.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            # Leave room on every GPU for activations: weights alone almost fill a T4.
            n_gpu = torch.cuda.device_count()
            cap = cfg.get("max_gpu_memory", "11GiB" if n_gpu > 1 else None)
            max_memory = {i: cap for i in range(n_gpu)} if cap else None
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map="auto",
                                                              max_memory=max_memory).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        self.max_tokens = cfg.get("max_tokens", 4096)
        self.yes_ids = self._answer_ids(["Yes", " Yes", "yes", " yes"])
        self.no_ids = self._answer_ids(["No", " No", "no", " no"])

    def _answer_ids(self, variants: list[str]) -> list[int]:
        ids = {self.tokenizer(v, add_special_tokens=False)["input_ids"][0] for v in variants}
        return sorted(ids)

    def build_prompt(self, c: Conversation, rho: float) -> str:
        msgs = prefix_messages(c, rho)
        lines = [message_line(m) for m in msgs]
        counts = [len(self.tokenizer(x, add_special_tokens=False)["input_ids"]) + 1 for x in lines]
        keep = select_messages([m.text for m in msgs], counts, self.max_tokens - 256)
        chat = "\n".join(lines[i] for i in keep)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(chat=chat)}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def fit(self, train, val, rho_train):
        self.selected = {"model_name": self.cfg.get("model_name"), "zero_shot": True}

    def _last_logits(self, enc):
        # Only the last position is needed. Running the decoder and the output layer
        # separately avoids building logits for every position (batch x tokens x vocab).
        hidden = self.model.model(**enc).last_hidden_state[:, -1, :]
        return self.model.lm_head(hidden).float()

    def _score(self, texts):
        torch = self.torch
        enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                             add_special_tokens=False).to(self.model.device)
        lp = torch.log_softmax(self._last_logits(enc), dim=-1)
        yes = torch.logsumexp(lp[:, self.yes_ids], dim=-1)
        no = torch.logsumexp(lp[:, self.no_ids], dim=-1)
        return torch.sigmoid(yes - no).cpu().numpy()

    def predict(self, convs, rho):
        torch = self.torch
        prompts = [self.build_prompt(c, rho) for c in convs]
        lengths = [len(self.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        max_bs = self.cfg.get("batch_size", 4)
        budget = self.cfg.get("tokens_per_batch", 8192)   # longest prompt x batch size
        order = list(np.argsort(lengths))
        batches, cur = [], []
        for j in order:
            if cur and (len(cur) >= max_bs or (len(cur) + 1) * lengths[j] > budget):
                batches.append(cur)
                cur = []
            cur.append(j)
        if cur:
            batches.append(cur)
        p_yes = np.zeros(len(prompts))
        with torch.no_grad():
            for idx in batches:
                pending = [idx]
                while pending:                            # on out-of-memory, split the batch in half
                    part = pending.pop(0)
                    try:
                        p_yes[part] = self._score([prompts[j] for j in part])
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if len(part) == 1:
                            raise
                        h = len(part) // 2
                        pending = [part[:h], part[h:]] + pending
                        log.warning("out of GPU memory, retrying with batch size %d", h)
                torch.cuda.empty_cache()
            log.info("M4 scored %d prompts at rho=%.2f", len(prompts), rho)
        return p_yes, (p_yes >= 0.5).astype(int)

def stratified_subset(convs: list[Conversation], size: int, seed: int) -> list[Conversation]:
    """Stratified random subset that keeps the class ratio of ``convs``."""
    if size >= len(convs):
        return list(convs)
    rng = np.random.default_rng(seed)
    out = []
    for k in (0, 1):
        group = [c for c in convs if c.label == k]
        n = max(1, round(size * len(group) / len(convs))) if group else 0
        out += [group[i] for i in sorted(rng.choice(len(group), min(n, len(group)), replace=False))]
    return sorted(out, key=lambda c: c.conv_id)
