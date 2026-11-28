# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import ZeroCenteredRMSNorm
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.gemma3_text import checkpoint
from mlx_lm.models.gemma3_text.config import ModelArgs
from mlx_lm.models.gemma3_text.layers import TransformerBlock

__all__ = [
    "Gemma3TextModel",
    "Model",
    "make_cache",
]


class Gemma3TextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.window_size = args.sliding_window
        self.sliding_window_pattern = args.sliding_window_pattern
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        assert self.vocab_size > 0
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args=args, layer_idx=layer_idx)
            for layer_idx in range(args.num_hidden_layers)
        ]
        self.norm = ZeroCenteredRMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        *,
        cache: ModelCacheHandle,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)
        h = h * mx.array(self.args.hidden_size**0.5, mx.bfloat16).astype(h.dtype)

        global_mask = create_attention_mask(h, cache[self.sliding_window_pattern - 1])

        if self.sliding_window_pattern > 1:
            sliding_window_mask = create_attention_mask(
                h,
                cache[0],
                window_size=self.window_size,
            )
        else:
            sliding_window_mask = None
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            is_global = (
                i % self.sliding_window_pattern == self.sliding_window_pattern - 1
            )
            mask = global_mask if is_global else sliding_window_mask
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


def make_cache(args: ModelArgs):
    caches = []
    for i in range(args.num_hidden_layers):
        if i % args.sliding_window_pattern == args.sliding_window_pattern - 1:
            caches.append(legacy_cache.KVCache())
        else:
            caches.append(legacy_cache.RotatingKVCache(max_size=args.sliding_window))
    return caches


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Gemma3TextModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.tie_word_embeddings = False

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
        out = self.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return make_cache(self.args)
