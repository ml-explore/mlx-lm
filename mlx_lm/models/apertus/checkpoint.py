# Copyright © 2023 Apple Inc.

__all__ = [
    "sanitize",
    "sanitize_language_model",
]


def sanitize_language_model(language_model, weights, prefix):
    """Sanitize the language model's weights, whose names start with prefix."""
    return {
        k: v.squeeze() if k.endswith(("alpha_p", "alpha_n")) else v
        for k, v in weights.items()
    }


def sanitize(model, weights):
    weights = sanitize_language_model(model.model, weights, prefix="model.")
    if model.args.tie_word_embeddings:
        weights.pop("lm_head.weight", None)
    return weights
