# Copyright © 2026 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import LayerEntry, ModelCacheHandle, TokenStorageFactory
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.nanbeige import checkpoint
from mlx_lm.models.nanbeige.config import ModelArgs
from mlx_lm.models.nanbeige.layers import TransformerBlock

__all__ = [
    "Model",
    "NanbeigeModel",
]


class NanbeigeModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.num_loops = args.effective_num_loops
        self.skip_loop_final_norm = args.skip_loop_final_norm
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args=args) for _ in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        h = self.embed_tokens(inputs)

        n_layers = len(self.layers)

        mask = create_attention_mask(h, cache[0])

        # The layer stack is applied num_loops times with shared weights.
        # Each loop has its own KV cache entries and, unless
        # skip_loop_final_norm is set, ends with the final RMSNorm.
        for loop_idx in range(self.num_loops):
            loop_cache = cache[loop_idx * n_layers : (loop_idx + 1) * n_layers]
            for layer, c in zip(self.layers, loop_cache):
                h = layer(h, mask=mask, cache=c)
            if not self.skip_loop_final_norm:
                h = self.norm(h)

        if self.skip_loop_final_norm:
            h = self.norm(h)
        return h


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = NanbeigeModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        out = self.model(inputs, cache=cache)
        if self.args.tie_word_embeddings:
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
        return [
            legacy_cache.KVCache()
            for _ in range(self.model.num_loops * len(self.model.layers))
        ]

    def layer_caches(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> list[LayerEntry]:
        """Each loop over the layers has its own caches."""
        caches: list[LayerEntry] = []
        for _ in range(self.model.num_loops):
            for layer in self.layers:
                caches.append(
                    layer.layer_cache(dtype=dtype, token_storage=token_storage)
                )
        return caches
