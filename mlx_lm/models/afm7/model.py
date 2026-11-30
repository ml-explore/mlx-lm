# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import LayerEntry, ModelCacheHandle, TokenStorageFactory
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.afm7.config import ModelArgs
from mlx_lm.models.afm7.layers import KVReuseTransformerBlock, TransformerBlock
from mlx_lm.models.base import BaseModel
from mlx_lm.models.cache import KVCache

__all__ = [
    "AFMModel",
    "Model",
]


class AFMModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size

        self.embedding = nn.Embedding(args.vocab_size, args.hidden_dim)
        self.layers = [
            TransformerBlock(args)
            for _ in range(args.num_layers - args.num_kv_reuse_layers)
        ]
        self.kv_reuse_layers = [
            KVReuseTransformerBlock(args) for _ in range(args.num_kv_reuse_layers)
        ]
        self.output_norm = nn.RMSNorm(args.hidden_dim, eps=args.rms_norm_eps)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        h = self.embedding(inputs)

        mask = create_attention_mask(h, cache[0])

        # Read before the layers write this step.
        offset = cache[-1].offset

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=mask, cache=c)

        keys, values = cache[-1].keys_and_values()
        for layer in self.kv_reuse_layers:
            h = layer(h, keys, values, offset, mask, cache=cache[-1])

        return self.output_norm(h)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = AFMModel(args)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        out = self.model(inputs, cache=cache)
        out = self.model.embedding.as_linear(out)
        return out

    @property
    def layers(self):
        return self.model.layers + self.model.kv_reuse_layers

    def layer_caches(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> list[LayerEntry]:
        """Only the layers before the KV-reuse ones keep keys and values."""
        return [
            layer.layer_cache(dtype=dtype, token_storage=token_storage)
            for layer in self.model.layers
        ]

    def make_cache(self):
        return [KVCache() for _ in range(len(self.model.layers))]
