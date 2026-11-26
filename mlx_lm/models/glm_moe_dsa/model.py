# Copyright © 2025 Apple Inc.

from typing import Any, Optional

import mlx.core as mx

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.deepseek_v32.model import DeepseekV32Model
from mlx_lm.models.deepseek_v32.model import Model as DSV32Model
from mlx_lm.models.glm_moe_dsa.config import ModelArgs
from mlx_lm.models.glm_moe_dsa.layers import GlmMoeDsaDecoderLayer

__all__ = [
    "GlmMoeDsaModel",
    "Model",
]


class GlmMoeDsaModel(DeepseekV32Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.layers = [
            GlmMoeDsaDecoderLayer(config, idx)
            for idx in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        x: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        h = self.embed_tokens(x)

        if cache is None:
            cache = [None] * len(self.pipeline_layers)
        mask = create_attention_mask(
            h, cache[0][0] if cache[0] else None, return_array=True
        )

        h = self.pipeline_receive(h)

        prev_topk_indices = None
        for layer, c in zip(self.pipeline_layers, cache):
            h, prev_topk_indices = layer(h, mask, c, prev_topk_indices)

        # The send waits on the first of the last layer's caches.
        send_cache = None
        if cache[-1] is not None:
            send_cache = cache[-1][0]
        h = self.pipeline_send(h, cache=send_cache)

        return self.norm(h)


class Model(DSV32Model):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.model = GlmMoeDsaModel(config)

    def make_cache(self):
        # Shared layers run no indexer, so they get no indexer KVCache.
        caches = []
        for layer in self.layers:
            if getattr(layer.self_attn, "skip_topk", False):
                caches.append(legacy_cache.CacheList(legacy_cache.KVCache()))
            else:
                caches.append(
                    legacy_cache.CacheList(
                        legacy_cache.KVCache(), legacy_cache.KVCache()
                    )
                )
        return caches
