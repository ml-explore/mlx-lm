# Copyright © 2023 Apple Inc.

import mlx.core as mx

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.base import BaseModel
from mlx_lm.models.phixtral import checkpoint
from mlx_lm.models.phixtral.config import ModelArgs
from mlx_lm.models.phixtral.layers import OutputHead, TransformerDecoder

__all__ = [
    "Model",
]


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.model_type = config.model_type
        self.transformer = TransformerDecoder(config)
        self.lm_head = OutputHead(config)
        self.args = config

    def __call__(
        self,
        inputs: mx.array,
        *,
        cache: ModelCacheHandle | None = None,
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        mask = create_attention_mask(inputs, cache[0])
        y = self.transformer(inputs, mask=mask, cache=cache)
        return self.lm_head(y)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.transformer.h
