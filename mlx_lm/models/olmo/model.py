# Copyright © 2023 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.models.base import BaseModel
from mlx_lm.models.olmo.config import ModelArgs
from mlx_lm.models.olmo.layers import Transformer

__all__ = [
    "Model",
    "OlmoModel",
]


class OlmoModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.transformer = Transformer(args)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        return self.transformer(inputs, cache=cache)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.model_type = args.model_type
        self.model = OlmoModel(args)
        self.args = args

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        return self.model(inputs, cache=cache)

    @property
    def layers(self):
        return self.model.transformer.blocks
