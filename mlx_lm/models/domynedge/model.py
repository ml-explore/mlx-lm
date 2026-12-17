# Copyright © 2026 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_linear

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.domynedge import checkpoint
from mlx_lm.models.domynedge.config import ModelArgs
from mlx_lm.models.domynedge.layers import TransformerBlock

__all__ = [
    "DomynEdgeModel",
    "Model",
    "make_cache",
    "shard_layers",
]


class DomynEdgeModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.full_idx = next(
            (i for i, l in enumerate(self.layers) if not l.is_sliding), None
        )
        self.swa_idx = next(
            (i for i, l in enumerate(self.layers) if l.is_sliding), None
        )

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)

        if cache is None:
            cache = [None] * len(self.layers)

        full_mask = swa_mask = None
        if self.full_idx is not None:
            full_mask = create_attention_mask(h, cache[self.full_idx])
        if self.swa_idx is not None:
            swa_mask = create_attention_mask(
                h, cache[self.swa_idx], window_size=self.args.sliding_window
            )

        for layer, c in zip(self.layers, cache):
            mask = swa_mask if layer.is_sliding else full_mask
            h = layer(h, mask, c)

        return self.norm(h)


def make_cache(args: ModelArgs):
    return [
        (
            RotatingKVCache(max_size=args.sliding_window)
            if layer_type == "sliding_attention"
            else KVCache()
        )
        for layer_type in args.layer_types
    ]


def shard_layers(layers, group: mx.distributed.Group):
    """Shard the decoder layers for tensor parallelism."""
    N = group.size()
    attn = layers[0].attention
    if attn.n_heads % N or attn.n_kv_heads % N:
        raise ValueError(
            f"Cannot shard {attn.n_heads} heads and {attn.n_kv_heads} "
            f"KV heads over {N} devices."
        )
    for layer in layers:
        attn = layer.attention
        attn.q_proj = shard_linear(attn.q_proj, "all-to-sharded", group=group)
        attn.k_proj = shard_linear(attn.k_proj, "all-to-sharded", group=group)
        attn.v_proj = shard_linear(attn.v_proj, "all-to-sharded", group=group)
        attn.o_proj = shard_linear(attn.o_proj, "sharded-to-all", group=group)
        attn.n_heads //= N
        attn.n_kv_heads //= N

        ff = layer.feedforward
        ff.gate_proj = shard_linear(ff.gate_proj, "all-to-sharded", group=group)
        ff.up_proj = shard_linear(ff.up_proj, "all-to-sharded", group=group)
        ff.down_proj = shard_linear(ff.down_proj, "sharded-to-all", group=group)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = DomynEdgeModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    def shard(self, group: Optional[mx.distributed.Group] = None):
        shard_layers(self.model.layers, group or mx.distributed.init())

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return make_cache(self.args)
