"""Model registry. Heavy dependencies (torch, transformers) are imported lazily."""

from __future__ import annotations

MODEL_IDS = ["b0", "m1", "m2", "m2_noshortcut", "m3", "m4"]


def build_model(model_id: str, cfg: dict, seed: int, workdir: str | None = None):
    if model_id == "b0":
        from .b0_bfpsr import BFPSR
        return BFPSR(cfg, seed, workdir)
    if model_id == "m1":
        from .m1_contrastive import ContrastiveSVM
        return ContrastiveSVM(cfg, seed, workdir)
    if model_id in ("m2", "m2_noshortcut"):
        from .m2_hybrid import HybridSVM
        return HybridSVM(cfg, seed, workdir, drop_shortcuts=model_id == "m2_noshortcut")
    if model_id == "m3":
        from .m3_llama import LlamaClassifier
        return LlamaClassifier(cfg, seed, workdir)
    if model_id == "m4":
        from .m4_zeroshot import ZeroShotLLM
        return ZeroShotLLM(cfg, seed, workdir)
    raise ValueError(f"Unknown model '{model_id}', choose from {MODEL_IDS}")
