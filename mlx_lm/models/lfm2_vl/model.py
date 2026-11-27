# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.models.base import BaseModel
from mlx_lm.models.lfm2.model import Lfm2Model, make_cache
from mlx_lm.models.lfm2_vl import checkpoint
from mlx_lm.models.lfm2_vl.config import ModelArgs

__all__ = [
    "Lfm2VlModel",
    "Model",
]


class Lfm2VlModel(nn.Module):
    """Puts the language model at model.language_model, as the checkpoint names it."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = Lfm2Model(args.text)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Lfm2VlModel(args)

    def __call__(
        self,
        inputs: mx.array,
        *,
        cache: ModelCacheHandle | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if cache is None:
            batch = input_embeddings if input_embeddings is not None else inputs
            cache = self.transient_cache(batch)
        language_model = self.model.language_model
        out = language_model(inputs, cache=cache, input_embeddings=input_embeddings)
        return language_model.embed_tokens.as_linear(out)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.language_model.layers

    def make_cache(self):
        return make_cache(self.layers)
