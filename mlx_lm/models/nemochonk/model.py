# Copyright © 2026 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.nemochonk import checkpoint
from mlx_lm.models.nemochonk.config import ModelArgs
from mlx_lm.models.nemochonk.layers import NemoChonkDecoderLayer

__all__ = [
    "Model",
    "NemoChonkModel",
]


class NemoChonkModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [NemoChonkDecoderLayer(args, spec) for spec in args.blocks]
        self.head_read_weight = (
            mx.ones((args.num_residuals,), dtype=mx.float32) / args.num_residuals
        )
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        fa_cache = (
            cache[self.fa_idx][0]
            if self.fa_idx is not None and cache[self.fa_idx] is not None
            else None
        )
        fa_mask = create_attention_mask(h, fa_cache, return_array=True)
        ssm_mask = (
            create_ssm_mask(h, cache[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        streams = mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.num_residuals, self.args.hidden_size),
        )
        for layer, c in zip(self.layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            streams = layer(streams, mask=mask, cache=c)

        hw = self.head_read_weight.astype(streams.dtype)[None, None, :, None]
        return self.norm(mx.sum(streams * hw, axis=2))


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = NemoChonkModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        out = self.model(inputs, cache=cache)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            ArraysCache(size=2) if layer.is_linear else CacheList(KVCache(), KVCache())
            for layer in self.layers
        ]
