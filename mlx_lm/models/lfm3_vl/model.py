# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.lfm3.layers import DecoderLayer
from mlx_lm.models.lfm3.model import Lfm3Model, make_cache
from mlx_lm.models.lfm3_vl import checkpoint
from mlx_lm.models.lfm3_vl.config import ModelArgs

__all__ = [
    "Lfm3VlModel",
    "Model",
]


class Lfm3VlModel(nn.Module):
    """Puts the language model at model.language_model, as the checkpoint names it."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = Lfm3Model(args.text)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Lfm3VlModel(args)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        language_model = self.model.language_model
        out = language_model(inputs, cache, input_embeddings)
        if self.args.text.tie_word_embeddings:
            return language_model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.language_model.layers

    def make_cache(self) -> list[Any]:
        return make_cache(self.layers, self.args.text.sliding_window)
