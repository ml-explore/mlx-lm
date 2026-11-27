# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.base import BaseModel
from mlx_lm.models.youtu_llm import checkpoint
from mlx_lm.models.youtu_llm.config import ModelArgs
from mlx_lm.models.youtu_llm.layers import YoutuLLMDecoderLayer

__all__ = [
    "Model",
    "YoutuLLMModel",
]


class YoutuLLMModel(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            YoutuLLMDecoderLayer(config=config) for _ in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        h = self.embed_tokens(inputs)

        mask = create_attention_mask(h, cache[0])

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = YoutuLLMModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        out = self.model(inputs, cache=cache)
        if self.config.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.layers
