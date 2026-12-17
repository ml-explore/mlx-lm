# Copyright © 2026 Apple Inc.

import threading

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.kernels.sparse_attention import indexed_attention
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.common import ZeroCenteredRMSNorm
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.models.muse_glimmer.config import ModelArgs

__all__ = [
    "Attention",
    "DecoderLayer",
    "MLP",
]

# Single-slot cache for the window index table: every sliding layer in one
# forward shares the same (L, offset, S, window) key. A lock keeps concurrent
# generations from swapping the slot mid-build.
_idx_lock = threading.Lock()
_idx_slot = [None, None]


def _window_indices(L, offset, S, window):
    """Cache-local key indices of each query's window, -1 outside the cache.

    Queries are the last L of [0, offset) and the cache holds [offset-S, offset).
    """
    key = (L, offset, S, window)
    with _idx_lock:
        if _idx_slot[0] != key:
            # Cache-local query positions: the last L of [0, S).
            q = mx.arange(S - L, S, dtype=mx.int32)[:, None]
            idx = q - (window - 1) + mx.arange(window, dtype=mx.int32)[None, :]
            idx = mx.where(idx >= 0, idx, -1)
            mx.eval(idx)
            _idx_slot[0] = key
            _idx_slot[1] = idx
        return _idx_slot[1]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor

        self.layer_type = args.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.use_rope = bool(args.layer_rope_theta[layer_idx])
        self.window = args.sliding_window

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)

        self.eps = args.rms_norm_eps
        if self.use_rope:
            self.rope = nn.RoPE(self.head_dim, traditional=False, base=args.rope_theta)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        # Scaleless QK-norm over head_dim; Q additionally scaled.
        q = mx.fast.rms_norm(q, None, self.eps) * self.qk_scale_factor
        k = mx.fast.rms_norm(k, None, self.eps)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = None
        if (
            isinstance(mask, mx.array)
            and self.is_sliding
            and (
                cache is None
                or (isinstance(cache, RotatingKVCache) and cache.keep == 0)
            )
        ):
            # The array mask is a pure window mask. Attend over each query's
            # window rows in one kernel instead of materializing scores.
            out = self._window_attention(q, k, v, cache)
        if out is None:
            out = scaled_dot_product_attention(
                q, k, v, cache=cache, scale=self.scale, mask=mask
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)

        # Glimmer's output gate.
        out = out * mx.sigmoid(self.gate_proj(x))
        return self.o_proj(out)

    def _window_attention(self, q, k, v, cache):
        B, H, L, D = q.shape
        if B != 1 or D != self.head_dim or q.dtype not in (mx.bfloat16, mx.float16):
            return None
        S = k.shape[2]
        offset = cache.offset if cache is not None else L
        idx = _window_indices(L, offset, S, self.window)
        out = indexed_attention(
            mx.contiguous(q).reshape(H, L, D),
            k.reshape(-1, D).reshape(self.n_kv_heads, S, D),
            v.reshape(self.n_kv_heads, S, D),
            idx,
            self.scale,
        )
        if out is None:
            return None
        return out.reshape(B, H, L, D)


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = ZeroCenteredRMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.post_attention_layernorm = ZeroCenteredRMSNorm(
            args.hidden_size, eps=args.post_norm_eps
        )
        self.pre_feedforward_layernorm = ZeroCenteredRMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.post_feedforward_layernorm = ZeroCenteredRMSNorm(
            args.hidden_size, eps=args.post_norm_eps
        )

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        residual = x
        h = self.input_layernorm(x)
        h = self.self_attn(h, mask, cache)
        h = self.post_attention_layernorm(h)
        h = residual + h

        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        return residual + h
