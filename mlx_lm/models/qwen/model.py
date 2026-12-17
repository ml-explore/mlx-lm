# Copyright © 2023 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.base import BaseModel
from mlx_lm.models.qwen.config import ModelArgs
from mlx_lm.models.qwen.layers import TransformerBlock

__all__ = [
    "Model",
    "QwenModel",
]


class QwenModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.wte = nn.Embedding(args.vocab_size, args.hidden_size)
        self.h = [TransformerBlock(args) for _ in range(args.num_hidden_layers)]
        self.ln_f = nn.RMSNorm(args.hidden_size, eps=args.layer_norm_epsilon)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        x = self.wte(inputs)

        mask = create_attention_mask(x, cache[0])

        for layer, c in zip(self.h, cache):
            x = layer(x, mask=mask, cache=c)

        return self.ln_f(x)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.model_type = config.model_type
        self.transformer = QwenModel(config)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=not config.no_bias
        )
        self.args = config

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        y = self.transformer(inputs, cache=cache)
        return self.lm_head(y)

    @property
    def layers(self):
        return self.transformer.h
