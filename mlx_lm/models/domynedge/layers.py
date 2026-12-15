# Copyright © 2026 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.domynedge.config import ModelArgs

__all__ = [
    "Attention",
    "FeedForward",
    "TransformerBlock",
]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads
        self.head_dim = head_dim = args.head_sizes[layer_idx]
        self.scale = head_dim**-0.5
        self.eps = args.rms_norm_eps
        bias = args.attention_bias

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=bias)

        # The checkpoint has a weight for k_norm only.
        self.k_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)

        self.use_rope = args.position_layers[layer_idx] == "rope"
        if self.use_rope:
            # Same float32 frequencies as the reference, to match it at long offsets.
            exponents = mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim
            freqs = args.rope_theta**exponents
            self.rope = nn.RoPE(head_dim, traditional=False, freqs=freqs)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape

        queries = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)

        queries = mx.fast.rms_norm(queries, None, self.eps).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"
        self.attention = Attention(args, layer_idx)
        self.feedforward = FeedForward(args.hidden_size, args.intermediate_size)
        eps = args.rms_norm_eps
        self.pre_attention_norm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.post_attention_norm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.pre_feedforward_norm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.post_feedforward_norm = nn.RMSNorm(args.hidden_size, eps=eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.attention(self.pre_attention_norm(x), mask, cache)
        h = x + self.post_attention_norm(r)
        r = self.feedforward(self.pre_feedforward_norm(h))
        return h + self.post_feedforward_norm(r)
