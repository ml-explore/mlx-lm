# Copyright © 2026 Apple Inc.

import mlx.core as mx

__all__ = [
    "sanitize",
    "sanitize_language_model",
]


def sanitize_language_model(
    language_model, weights: dict[str, mx.array], prefix: str
) -> dict[str, mx.array]:
    """Sanitize the language model's weights, whose names start with prefix."""
    sanitized = {}
    for name, param in weights.items():
        name = name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
        if (
            name.endswith("conv.weight")
            and param.ndim == 3
            and param.shape[-1] > param.shape[1]
        ):
            param = param.transpose(0, 2, 1)
        sanitized[name] = param
    return sanitized


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    weights = {k.removeprefix("language_model."): v for k, v in weights.items()}
    if model.args.tie_word_embeddings:
        weights = {k: v for k, v in weights.items() if not k.startswith("lm_head.")}
    return sanitize_language_model(model.model, weights, prefix="model.")
