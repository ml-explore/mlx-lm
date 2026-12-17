# Copyright © 2026 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.models.apertus1p5 import checkpoint
from mlx_lm.models.apertus1p5.config import ModelArgs
from mlx_lm.models.apertus.model import ApertusModel
from mlx_lm.models.base import BaseModel

__all__ = [
    "Apertus1p5Model",
    "Model",
]


class Apertus1p5Model(nn.Module):
    """Puts the language model at model.language_model, as the checkpoint names it."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = ApertusModel(args.text)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Apertus1p5Model(args)
        text = args.text
        if not text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                text.hidden_size, text.output_vocab_size, bias=False
            )

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        language_model = self.model.language_model
        out = language_model(inputs, cache=cache)
        text = self.args.text
        if text.tie_word_embeddings:
            out = language_model.embed_tokens.as_linear(out)
            if text.output_vocab_size < text.vocab_size:
                out = out[..., : text.output_vocab_size]
            return out
        return self.lm_head(out)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.language_model.layers
