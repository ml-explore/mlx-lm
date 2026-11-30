# Copyright © 2026 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import LayerEntry, ModelCacheHandle, TokenStorageFactory
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.longcat_flash.layers import LongcatFlashDecoderLayer
from mlx_lm.models.longcat_flash.model import Model as LongcatFlashLM
from mlx_lm.models.longcat_flash_ngram import checkpoint
from mlx_lm.models.longcat_flash_ngram.config import ModelArgs
from mlx_lm.models.longcat_flash_ngram.layers import NgramEmbedding

__all__ = [
    "LongcatFlashNgramModel",
    "Model",
]


class LongcatFlashNgramModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_layers = args.num_layers
        self.ngram_embeddings = NgramEmbedding(args)
        self.layers = [LongcatFlashDecoderLayer(args) for _ in range(args.num_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:

        h = self.ngram_embeddings(inputs, cache=cache[0])

        mask = create_attention_mask(h, cache[1][0], return_array=True)

        for layer, c in zip(self.layers, cache[1:]):
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = LongcatFlashNgramModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        out = self.model(inputs, cache=cache)
        return self.lm_head(out)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def cast_predicate(self):
        return LongcatFlashLM.cast_predicate.fget(self)

    @property
    def quant_predicate(self):
        return LongcatFlashLM.quant_predicate.fget(self)

    def shard(self, group: Optional[mx.distributed.Group] = None):
        LongcatFlashLM.shard(self, group)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [legacy_cache.ArraysCache(size=1)] + [
            legacy_cache.CacheList(legacy_cache.KVCache(), legacy_cache.KVCache())
            for _ in self.model.layers
        ]

    def layer_caches(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> list[LayerEntry]:
        """The n-gram embedding's cache comes before the layers'."""
        ngram_tokens = self.model.ngram_embeddings.layer_cache(
            dtype=dtype, token_storage=token_storage
        )

        attention_caches = [
            layer.layer_cache(dtype=dtype, token_storage=token_storage)
            for layer in self.layers
        ]
        return [ngram_tokens] + attention_caches
