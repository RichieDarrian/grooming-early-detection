"""Build tiny random-weight models for offline smoke tests of M1-M4.

They only check that the code runs end to end. Never use them for results.

Usage:
    python tests/make_tiny_models.py --out models/tiny
Then pass e.g. ``--set encoder=models/tiny/roberta`` to 04_train_predict.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def train_tokenizer(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/tiny")
    args = ap.parse_args()
    out = Path(args.out)

    from transformers import (LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification,
                              PreTrainedTokenizerFast, RobertaConfig, RobertaModel)

    words = ("hi hello ok yeah lol what how are you doing today school game music movie later "
             "sure nice cool idk maybe tonight weekend homework phone kite harbor lantern velvet "
             "piano river garden ticket yes no chat log conversation grooming signs answer").split()
    texts = [" ".join(words[i:] + words[:i]) for i in range(len(words))] + ["[A] [B] [C] <url> <num>"]
    tok = train_tokenizer(texts * 5)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>",
                                   pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
                                   cls_token="<s>", sep_token="</s>")
    vocab = len(fast)

    r = out / "roberta"
    RobertaModel(RobertaConfig(vocab_size=vocab, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                               intermediate_size=64, max_position_embeddings=130, pad_token_id=1)
                 ).save_pretrained(r)
    fast.save_pretrained(r)

    lcfg = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
                pad_token_id=fast.pad_token_id, bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id)
    LlamaForSequenceClassification(LlamaConfig(num_labels=2, **lcfg)).save_pretrained(out / "llama_cls")
    fast.save_pretrained(out / "llama_cls")
    LlamaForCausalLM(LlamaConfig(**lcfg)).save_pretrained(out / "llama_chat")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out / "llama_chat")
    print(f"Tiny models written to {out}")


if __name__ == "__main__":
    main()
