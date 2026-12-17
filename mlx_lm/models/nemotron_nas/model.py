# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import LayerEntry, ModelCacheHandle, TokenStorageFactory
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.nemotron_nas import checkpoint
from mlx_lm.models.nemotron_nas.config import ModelArgs
from mlx_lm.models.nemotron_nas.layers import TransformerBlock

__all__ = [
    "Model",
    "NemotronNASModel",
]


class NemotronNASModel(nn.Module):
    """The core Nemotron-NAS style transformer model."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args=args, layer_idx=i)
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.num_attn_layers = sum(1 for layer in self.layers if layer.has_attention)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        h = self.embed_tokens(inputs)

        mask = create_attention_mask(h, cache[0])

        cache_idx = 0
        for layer in self.layers:
            if layer.has_attention:
                c = cache[cache_idx]
                cache_idx += 1
            else:
                c = None
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


class Model(BaseModel):

    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = NemotronNASModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        else:
            self.lm_head = None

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
        return [legacy_cache.KVCache() for layer in self.layers if layer.has_attention]

    def layer_caches(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> list[LayerEntry]:
        return [
            layer.layer_cache(dtype=dtype, token_storage=token_storage)
            for layer in self.layers
            if layer.has_attention
        ]
