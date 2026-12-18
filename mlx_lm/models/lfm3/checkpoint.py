# Copyright © 2026 Apple Inc.

import mlx.core as mx

__all__ = [
    "sanitize",
]


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    sanitized = {}
    for name, param in weights.items():
        name = name.removeprefix("language_model.")
        name = name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
        if model.args.tie_word_embeddings and name.startswith("lm_head."):
            continue
        if (
            name.endswith("conv.weight")
            and param.ndim == 3
            and param.shape[-1] > param.shape[1]
        ):
            param = param.transpose(0, 2, 1)
        sanitized[name] = param
    return sanitized
