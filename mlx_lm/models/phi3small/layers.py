# Copyright © 2023 Apple Inc.

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import RawKVCache, RawKVCacheHandle, TokenStorageFactory
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.phi3small.config import ModelArgs

__all__ = [
    "Attention",
    "MLP",
    "TransformerBlock",
    "gegelu",
    "gegelu_impl",
]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads
        self.n_q_per_kv = n_heads // n_kv_heads

        self.head_dim = head_dim = args.hidden_size // n_heads

        self.query_key_value = nn.Linear(
            dim, (self.n_heads + 2 * self.n_kv_heads) * head_dim
        )
        self.dense = nn.Linear(dim, dim)

        if args.mup_use_scaling:
            norm_factor = head_dim / args.mup_attn_multiplier
        else:
            norm_factor = math.sqrt(head_dim)
        self.scale = 1.0 / norm_factor

        self.rope = nn.RoPE(
            head_dim,
            traditional=False,
            base=args.rope_embedding_base,
            scale=args.rope_position_scale,
        )

        if layer_idx % args.dense_attention_every_n_layers == 0:
            self.block_sparse = True
            self.blocksparse_block_size = args.blocksparse_block_size
            if self.blocksparse_block_size not in (32, 64):
                raise ValueError(
                    f"Unsupported block size {self.blocksparse_block_size}"
                )
            self.blocksparse_num_local_blocks = args.blocksparse_num_local_blocks
            self.blocksparse_vert_stride = args.blocksparse_vert_stride
        else:
            self.block_sparse = False

    def __call__(
        self, x: mx.array, *, mask: mx.array | None = None, cache: RawKVCacheHandle
    ) -> mx.array:
        B, L, D = x.shape

        qkv = self.query_key_value(x)
        qkv = qkv.reshape(B, L, -1, self.n_q_per_kv + 2, self.head_dim)
        queries = qkv[..., :-2, :].flatten(-3, -2)
        keys = qkv[..., -2, :]
        values = qkv[..., -1, :]

        # Prepare the queries, keys and values for the attention computation
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = cache.offset
        queries = self.rope(queries, offset=offset)
        keys = self.rope(keys, offset=offset)
        keys, values = cache.update_and_fetch(keys, values)

        if self.block_sparse:
            if isinstance(cache, RawKVCacheHandle):
                query_positions, key_positions = cache.qk_positions()
            else:
                # Legacy caches return their rows by slot: a batch cache pads
                # each sequence on the left, and a rotating one keeps the last
                # positions in a ring.
                query_positions = mx.array(offset).reshape(-1, 1) + mx.arange(L)
                key_positions = mx.arange(keys.shape[-2])[None]
                if isinstance(cache, legacy_cache.BatchRotatingKVCache):
                    first = cache.offset[:, None] - keys.shape[-2]
                    key_positions = first + key_positions
                    if cache.rotated:
                        key_positions = mx.roll(
                            key_positions, shift=cache._idx, axis=-1
                        )
                elif isinstance(cache, legacy_cache.BatchKVCache):
                    key_positions = key_positions - cache.left_padding[:, None]
            output = self._block_sparse_attention(
                queries,
                keys,
                values,
                scale=self.scale,
                mask=mask,
                query_positions=query_positions,
                key_positions=key_positions,
            )
        else:
            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.dense(output)

    def _block_sparse_attention(
        self,
        queries,
        keys,
        values,
        *,
        scale,
        mask,
        query_positions,
        key_positions,
    ):
        queries = scale * queries
        B = queries.shape[0]
        L = queries.shape[2]
        queries = mx.reshape(queries, (B, self.n_kv_heads, self.n_q_per_kv, L, -1))
        keys = mx.expand_dims(keys, 2)
        values = mx.expand_dims(values, 2)

        # TODO get rid of dense mask if we have a fill value
        allowed = self._block_sparse_mask(query_positions, key_positions)
        if mask is not None:
            allowed = allowed & mx.expand_dims(mask, -3)

        scores = queries @ mx.swapaxes(keys, -1, -2)
        # TODO, uncomment when faster
        # scores = mx.block_masked_mm(
        #   queries,
        #   mx.swapaxes(keys, -1, -2),
        #   mask_out=block_mask,
        #   block_size=self.blocksparse_block_size,
        # )

        scores = mx.where(allowed, scores, mx.array(-float("inf"), scores.dtype))
        scores = mx.softmax(scores, axis=-1, precise=True)
        # A padded query sees no key, and its softmax is NaN: zero it.
        scores = mx.where(allowed, scores, mx.array(0, scores.dtype))

        output = scores @ values
        # TODO, uncomment when faster
        # output = mx.block_masked_mm(
        #    scores, values, mask_lhs=block_mask, block_size=self.blocksparse_block_size
        # )
        return mx.reshape(output, (B, self.n_heads, L, -1))

    def _block_sparse_mask(self, query_positions, key_positions):
        """Which keys each query may attend to, [sequences, kv heads, queries
        per kv head, queries, keys], from the positions of each sequence's
        queries and keys."""
        block_size = self.blocksparse_block_size
        query_blocks = (query_positions // block_size)[:, None, :, None]
        key_blocks = (key_positions // block_size)[:, None, None, :]
        heads = mx.arange(1, self.n_heads + 1)[:, None, None]

        vertical = (key_blocks + heads) % self.blocksparse_vert_stride == 0
        local = query_blocks - key_blocks < self.blocksparse_num_local_blocks
        allowed = (query_blocks >= key_blocks) & (local | vertical)

        num_sequences, _, num_queries, num_keys = allowed.shape
        return allowed.reshape(
            num_sequences, self.n_kv_heads, self.n_q_per_kv, num_queries, num_keys
        )


@partial(mx.compile, shapeless=True)
def gegelu_impl(a_gelu, a_linear, limit):
    a_gelu = mx.where(
        mx.isinf(a_gelu),
        a_gelu,
        mx.clip(a_gelu, a_min=None, a_max=limit),
    )
    a_linear = mx.where(
        mx.isinf(a_linear),
        a_linear,
        mx.clip(a_linear, a_min=-limit, a_max=limit),
    )
    out_gelu = a_gelu * mx.sigmoid(1.702 * a_gelu)
    return out_gelu * (a_linear + 1.0)


def gegelu(x, limit):
    a_gelu, a_linear = x[..., ::2], x[..., 1::2]
    return gegelu_impl(a_gelu, a_linear, limit)


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = args.hidden_size
        hidden_dim = args.ff_intermediate_size
        self.gegelu_limit = args.gegelu_limit
        self.up_proj = nn.Linear(dim, 2 * hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, dim)

    def __call__(self, x) -> mx.array:
        x = self.up_proj(x)
        return self.down_proj(gegelu(x, self.gegelu_limit))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.hidden_size = args.hidden_size
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = nn.LayerNorm(
            args.hidden_size, eps=args.layer_norm_epsilon
        )
        self.post_attention_layernorm = nn.LayerNorm(
            args.hidden_size,
            eps=args.layer_norm_epsilon,
        )
        self.args = args

    def __call__(
        self, x: mx.array, *, mask: mx.array | None = None, cache: RawKVCacheHandle
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        out = h + r
        return out

    def layer_cache(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> RawKVCache:
        return RawKVCache(
            num_heads=self.self_attn.n_kv_heads,
            key_dim=self.self_attn.head_dim,
            dtype=dtype,
            token_storage=token_storage,
        )
