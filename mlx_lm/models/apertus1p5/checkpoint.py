# Copyright © 2026 Apple Inc.

from mlx_lm.models.apertus.checkpoint import sanitize_language_model

__all__ = [
    "sanitize",
]

# Only the language model runs here.
_TOKENIZERS = ("model.vision_tokenizer.", "model.audio_tokenizer.")


def sanitize(model, weights):
    weights = {k: v for k, v in weights.items() if not k.startswith(_TOKENIZERS)}
    if model.args.text.tie_word_embeddings:
        weights.pop("lm_head.weight", None)
    return sanitize_language_model(
        model.model.language_model, weights, prefix="model.language_model."
    )
