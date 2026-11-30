# Copyright © 2023 Apple Inc.

import math

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import (
    KVCache,
    KVCacheHandle,
    Mask,
    ModelCacheHandle,
    TokenStorageFactory,
)
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.moe import SwitchMLP
from mlx_lm.models.phixtral.config import ModelArgs

__all__ = [
    "Embd",
    "MOE",
    "OutputHead",
    "ParallelBlock",
    "RoPEAttention",
    "TransformerDecoder",
]


class Embd(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.wte = nn.Embedding(config.num_vocab, config.model_dim)

    def __call__(self, x):
        return self.wte(x)


class RoPEAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int, rotary_dim: int):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = dims // num_heads

        self.rope = nn.RoPE(rotary_dim, traditional=False)
        self.Wqkv = nn.Linear(dims, 3 * dims)
        self.out_proj = nn.Linear(dims, dims)

    def __call__(
        self, x: mx.array, *, mask: Mask | None = None, cache: KVCacheHandle
    ) -> mx.array:
        qkv = self.Wqkv(x)
        queries, keys, values = mx.split(qkv, 3, axis=-1)

        # Extract some shapes
        num_heads = self.num_heads
        B, L, D = queries.shape

        # Prepare the queries, keys and values for the attention computation
        queries = queries.reshape(B, L, num_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, num_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, num_heads, -1).transpose(0, 2, 1, 3)

        # Add RoPE to the queries and keys and combine them with the cache
        queries = self.rope(queries, offset=cache.offset)
        keys = self.rope(keys, offset=cache.offset)
        keys, values = cache.update_and_fetch(keys, values)

        queries = queries.astype(mx.float32)

        # Finally perform the attention computation
        scale = math.sqrt(1 / queries.shape[-1])

        output = scaled_dot_product_attention(
            queries.astype(mx.float32),
            keys,
            values,
            cache=cache,
            scale=scale,
            mask=mask,
        ).astype(values.dtype)
        output = output.moveaxis(2, 1).reshape(B, L, -1)

        return self.out_proj(output)


class MOE(nn.Module):
    def __init__(self, args: ModelArgs, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = args.num_local_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.switch_mlp = SwitchMLP(
            self.dim, self.hidden_dim, self.num_experts, bias=True
        )
        self.gate = nn.Linear(args.model_dim, self.num_experts, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = self.gate(x)

        k = self.num_experts_per_tok
        inds = mx.stop_gradient(mx.argpartition(-gates, kth=k - 1, axis=-1))[..., :k]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = mx.softmax(scores, axis=-1, precise=True)

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)

        return y


class ParallelBlock(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        dims = config.model_dim
        mlp_dims = dims * 4
        self.mixer = RoPEAttention(dims, config.num_heads, config.rotary_dim)
        self.ln = nn.LayerNorm(dims)
        self.moe = MOE(config, dims, mlp_dims)

    def __call__(
        self, x: mx.array, *, mask: Mask | None = None, cache: KVCacheHandle
    ) -> mx.array:
        h = self.ln(x)
        attn_h = self.mixer(h, mask=mask, cache=cache)
        ff_h = self.moe(h)
        return attn_h + ff_h + x

    def layer_cache(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> KVCache:
        return KVCache(
            num_heads=self.mixer.num_heads,
            key_dim=self.mixer.head_dim,
            dtype=dtype,
            read_by_model=True,
            token_storage=token_storage,
        )


class TransformerDecoder(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.embd = Embd(config)
        self.h = [ParallelBlock(config) for i in range(config.num_layers)]

    def __call__(
        self, x: mx.array, *, mask: Mask | None = None, cache: ModelCacheHandle
    ) -> mx.array:
        x = self.embd(x)

        for layer, c in zip(self.h, cache):
            x = layer(x, mask=mask, cache=c)
        return x


class OutputHead(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(config.model_dim)
        self.linear = nn.Linear(config.model_dim, config.num_vocab)

    def __call__(self, inputs):
        return self.linear(self.ln(inputs))
