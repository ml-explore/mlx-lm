# Copyright © 2026 Apple Inc.

import mlx.core as mx

from mlx_lm.models.checkpoint import from_llava_layout
from mlx_lm.models.lfm3.checkpoint import sanitize_language_model

__all__ = [
    "sanitize",
]

# Only the language model runs here.
_ENCODERS = ("model.vision_tower.", "model.multi_modal_projector.")


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    # MLX conversions made with mlx-vlm have the LLaVA layout.
    weights = {from_llava_layout(k): v for k, v in weights.items()}
    weights = {k: v for k, v in weights.items() if not k.startswith(_ENCODERS)}
    if model.args.text.tie_word_embeddings:
        weights = {k: v for k, v in weights.items() if not k.startswith("lm_head.")}
    return sanitize_language_model(
        model.model.language_model, weights, prefix="model.language_model."
    )
