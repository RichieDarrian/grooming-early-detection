"""M4, a zero-shot open-weight instruction-tuned LLM (reference, dos Santos & Guedes, 2026).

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
        name = cfg["model_name"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.device == "cuda":
            # bfloat16 where supported, float16 on older GPUs such as the T4.
            # device_map="auto" spreads a 7B model over two T4s on Kaggle.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            # Leave room on every GPU for activations, because the weights alone almost fill a T4.
            # On two T4s (15 GiB each) 11 GiB of weights per GPU leaves room for activations.
            n_gpus = torch.cuda.device_count()
            memory_per_gpu = cfg.get("max_gpu_memory") or ("11GiB" if n_gpus > 1 else None)
            max_memory = {gpu: memory_per_gpu for gpu in range(n_gpus)} if memory_per_gpu else None
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map="auto",
                                                              max_memory=max_memory).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        self.max_tokens = cfg["max_tokens"]
        self.yes_ids = self._answer_ids(["Yes", " Yes", "yes", " yes"])
        self.no_ids = self._answer_ids(["No", " No", "no", " no"])

    def _answer_ids(self, variants: list[str]) -> list[int]:
        """First token of every spelling of the answer, so "Yes" and " yes" both count."""
        return sorted({self.tokenizer(variant, add_special_tokens=False)["input_ids"][0] for variant in variants})

    def build_prompt(self, conv: Conversation, rho: float) -> str:
        """Chat template with the prefix, keeping 256 tokens free for the instructions."""
        prefix = prefix_messages(conv, rho)
        lines = [message_line(msg) for msg in prefix]
        token_counts = [len(self.tokenizer(line, add_special_tokens=False)["input_ids"]) + 1 for line in lines]
        keep = select_messages([msg.text for msg in prefix], token_counts, self.max_tokens - 256)
        chat = "\n".join(lines[i] for i in keep)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(chat=chat)}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def fit(self, train, val, rho_train):
        self.selected = {"model_name": self.cfg["model_name"], "zero_shot": True}

    def _last_logits(self, inputs):
        # Only the last position is needed. Running the decoder and the output layer
        # separately avoids building logits for every position (batch x tokens x vocab).
        hidden = self.model.model(**inputs).last_hidden_state[:, -1, :]
        return self.model.lm_head(hidden).float()

    def _score(self, prompts):
        """P(yes) = P(yes) / (P(yes) + P(no)) at the first answer position."""
        torch = self.torch
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                add_special_tokens=False).to(self.model.device)  # the template has them
        log_probs = torch.log_softmax(self._last_logits(inputs), dim=-1)
        log_p_yes = torch.logsumexp(log_probs[:, self.yes_ids], dim=-1)
        log_p_no = torch.logsumexp(log_probs[:, self.no_ids], dim=-1)
        return torch.sigmoid(log_p_yes - log_p_no).cpu().numpy()

    def predict(self, convs, rho):
        torch = self.torch
        prompts = [self.build_prompt(conv, rho) for conv in convs]
        lengths = [len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
        max_batch_size, token_budget = self.cfg["batch_size"], self.cfg["tokens_per_batch"]
        # Sorted by length, a batch closes at max_batch_size prompts or at longest x count > token_budget
        batches, batch = [], []
        for i in np.argsort(lengths):
            if batch and (len(batch) >= max_batch_size or (len(batch) + 1) * lengths[i] > token_budget):
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
        p_yes = np.zeros(len(prompts))
        with torch.no_grad():
            for batch in batches:
                pending = [batch]
                while pending:  # on out-of-memory, split the batch in half and retry
                    part = pending.pop(0)
                    try:
                        p_yes[part] = self._score([prompts[i] for i in part])
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if len(part) == 1:
                            raise
                        half = len(part) // 2
                        pending = [part[:half], part[half:]] + pending
                        log.warning("out of GPU memory, retrying with batch size %d", half)
                torch.cuda.empty_cache()
            log.info("M4 scored %d prompts at rho=%.2f", len(prompts), rho)
        return p_yes, (p_yes >= 0.5).astype(int)


def stratified_subset(convs: list[Conversation], size: int, seed: int) -> list[Conversation]:
    """Stratified random subset that keeps the class ratio of ``convs``."""
    if size >= len(convs):
        return list(convs)
    rng = np.random.default_rng(seed)
    subset = []
    for label in (0, 1):
        group = [conv for conv in convs if conv.label == label]
        n_group = max(1, round(size * len(group) / len(convs))) if group else 0
        subset += [group[i] for i in sorted(rng.choice(len(group), min(n_group, len(group)), replace=False))]
    return sorted(subset, key=lambda conv: conv.conv_id)
