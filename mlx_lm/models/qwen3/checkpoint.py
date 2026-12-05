# Copyright © 2023 Apple Inc.

__all__ = [
    "sanitize",
]

_FLAT_WEIGHT_PREFIXES = ("embed_tokens.", "layers.", "norm.", "lm_head.")


def sanitize(model, weights):
    # Official Qwen3-Embedding checkpoints omit the "model." prefix.
    if weights and all(k.startswith(_FLAT_WEIGHT_PREFIXES) for k in weights):
        weights = {
            k if k.startswith("lm_head.") else f"model.{k}": v
            for k, v in weights.items()
        }
    if model.args.tie_word_embeddings:
        weights.pop("lm_head.weight", None)
    return weights
