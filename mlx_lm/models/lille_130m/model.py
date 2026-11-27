# Copyright © 2025 Apple Inc.

import mlx.core as mx

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.models.base import BaseModel
from mlx_lm.models.lille_130m import checkpoint
from mlx_lm.models.lille_130m.config import ModelArgs
from mlx_lm.models.lille_130m.layers import Lille130

__all__ = [
    "Model",
]


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.transformer = Lille130(args)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        return self.transformer(inputs, cache=cache)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.transformer.layers
