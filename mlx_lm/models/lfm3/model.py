# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from mlx_lm.models.lfm3 import checkpoint
from mlx_lm.models.lfm3.config import ModelArgs
from mlx_lm.models.lfm3.layers import DecoderLayer

__all__ = [
    "Lfm3Model",
    "Model",
    "make_cache",
]


class Lfm3Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.embedding_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)

        layer_types = args.layer_types
        self.fa_idx = (
            layer_types.index("full_attention")
            if "full_attention" in layer_types
            else None
        )
        self.swa_idx = (
            layer_types.index("sliding_attention")
            if "sliding_attention" in layer_types
            else None
        )
        self.conv_idx = layer_types.index("conv") if "conv" in layer_types else None

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings

        if cache is None:
            cache = [None] * len(self.layers)

        masks = {}
        if self.fa_idx is not None:
            masks["full_attention"] = create_attention_mask(h, cache[self.fa_idx])
        if self.swa_idx is not None:
            masks["sliding_attention"] = create_attention_mask(
                h, cache[self.swa_idx], window_size=self.args.sliding_window
            )
        if self.conv_idx is not None:
            masks["conv"] = create_ssm_mask(h, cache[self.conv_idx])

        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, masks[layer.layer_type], cache=c)

        return self.embedding_norm(h)


def make_cache(layers: list[DecoderLayer], sliding_window: int | None) -> list[Any]:
    caches = []
    for layer in layers:
        if layer.layer_type == "conv":
            caches.append(ArraysCache(size=1))
        elif layer.layer_type == "sliding_attention":
            caches.append(RotatingKVCache(max_size=sliding_window))
        else:
            caches.append(KVCache())
    return caches


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Lfm3Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        return make_cache(self.layers, self.args.sliding_window)
