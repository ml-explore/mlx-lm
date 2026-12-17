# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import QuantizedShardedToAllLinear, sum_gradients

from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.common import precise_swiglu
from mlx_lm.layers.distributed import gather_last_axis
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.models.muse_spark.config import TextArgs
from mlx_lm.models.muse_spark.kernels import (
    norm_add_norm,
    post_expert_norm_combine,
    qk_norm,
    qk_norm_rope,
    rms_norm_sigmoid_gate,
)

__all__ = [
    "Attention",
    "InputScaleRMSNorm",
    "MoE",
    "MoEGate",
    "POOLED_TP_MAX_TOKENS",
    "PreciseLayerNorm",
    "PreciseSwiGLU",
    "TransformerBlock",
    "WINDOW_HEAD_DIMS",
    "WINDOW_KEY_ALIGN",
    "WINDOW_QUERY_BLOCK",
    "WeightlessRMSNorm",
    "gather_rows",
    "own_rows",
    "partial_product",
    "residual_gate_coefficients",
    "row_parallel_linear",
    "sum_own_rows",
    "supports_sum_scatter",
    "windowed_attention",
]

# Added to the sum of the top-k router scores.
_ROUTER_SCORE_EPS = 1e-15

POOLED_TP_MAX_TOKENS = 8

# Chunks of up to this many queries use one call; longer chunks use calls of at most
# this many queries.
WINDOW_QUERY_BLOCK = 512
# The first key of each call is a multiple of this, so that the attention kernel sums
# the keys in the same blocks as one call does.
WINDOW_KEY_ALIGN = 64
# Head sizes for which MLX always uses its fused attention kernel (for 192 and 256
# it can use other ops). Other sizes use one call.
WINDOW_HEAD_DIMS = (64, 72, 80, 96, 128)


class InputScaleRMSNorm(nn.Module):

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(self.weight * x, None, self.eps)


def own_rows(x: mx.array, group: mx.distributed.Group) -> mx.array:
    """The rows of this rank: [r * m, (r + 1) * m) with m = len(x) // N, then
    the last len(x) - N * m rows, which all ranks keep."""
    N, r = group.size(), group.rank()
    m = x.shape[0] // N
    own = x[r * m : (r + 1) * m]
    return mx.concatenate([own, x[N * m :]]) if x.shape[0] > N * m else own


def partial_product(linear: nn.Module, x: mx.array) -> mx.array:
    """A sharded-to-all layer without its all_sum: this rank's partial product."""
    assert "bias" not in linear, "Linear layers with a bias are not supported."
    if isinstance(linear, QuantizedShardedToAllLinear):
        # The same call as QuantizedShardedToAllLinear.__call__.
        return mx.quantized_matmul(
            x,
            linear["weight"],
            scales=linear["scales"],
            biases=linear.get("biases"),
            transpose=True,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
    return x @ linear["weight"].T


def sum_own_rows(x: mx.array, group: mx.distributed.Group) -> mx.array:
    """all_sum(x)[own rows]. Each rank sends only the rows of the other ranks."""
    N = group.size()
    m = x.shape[0] // N
    # With more than 2 ranks, the order of the adds can differ from all_sum.
    own = mx.distributed.sum_scatter(x[: N * m], group=group)
    if x.shape[0] == N * m:
        return own
    tail = mx.distributed.all_sum(x[N * m :], group=group)
    return mx.concatenate([own, tail])


def gather_rows(x: mx.array, group: mx.distributed.Group, rows: int) -> mx.array:
    """All `rows` rows from the rows of each rank (see own_rows)."""
    N = group.size()
    m = rows // N
    full = mx.distributed.all_gather(x[:m], group=group)
    return mx.concatenate([full, x[m:]]) if rows > N * m else full


def supports_sum_scatter(group: mx.distributed.Group) -> bool:
    """Whether the backend of group has sum_scatter. A collective: all ranks
    must call it at the same point."""
    # TODO: Replace this exception check with an API query when MLX has one.
    x = mx.array([0.0] * group.size())
    try:
        # Ring and MPI raise on every rank in eval, before they send data.
        mx.eval(mx.distributed.sum_scatter(x, group=group))
    except RuntimeError:
        return False
    return True


def windowed_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    cache: Any,
    scale: float,
    mask: mx.array | str | None,
    window: int,
) -> mx.array:
    """Attention of a sliding layer. With a mask array, each query reads only the
    keys in its window, in blocks of queries.
    The same as one call only with the fused attention kernel (WINDOW_HEAD_DIMS)."""
    L = queries.shape[2]
    if (
        not isinstance(mask, mx.array)
        or L <= WINDOW_QUERY_BLOCK
        or queries.shape[-1] not in WINDOW_HEAD_DIMS
        # The keys of a quantized cache are tuples.
        or hasattr(cache, "bits")
        # Left-padded queries see no keys, so their output depends on the call.
        or hasattr(cache, "left_padding")
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=scale, mask=mask
        )
    # The keys before the first query.
    start = keys.shape[2] - L
    # Blocks of nearly equal size, so that no block is small.
    n = (L + WINDOW_QUERY_BLOCK - 1) // WINDOW_QUERY_BLOCK
    bounds = [L * i // n for i in range(n + 1)]
    outputs = []
    for s, e in zip(bounds, bounds[1:]):
        k0 = max(0, start + s - window + 1)
        k0 = k0 // WINDOW_KEY_ALIGN * WINDOW_KEY_ALIGN
        k1 = start + e
        outputs.append(
            scaled_dot_product_attention(
                queries[:, :, s:e],
                keys[:, :, k0:k1],
                values[:, :, k0:k1],
                cache=cache,
                scale=scale,
                mask=mask[..., s:e, k0:k1],
            )
        )
    return mx.concatenate(outputs, axis=2)


class Attention(nn.Module):
    def __init__(self, args: TextArgs, *, use_rope: bool, use_sliding: bool):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads
        self.head_dim = head_dim = args.head_dim

        self.scale = head_dim**-0.5
        # Queries carry a tuned constant scale of their own, on top of the
        # usual 1/sqrt(head_dim) applied inside the attention call
        self.query_scale = args.qk_scale_factor
        self.eps = args.rms_norm_eps

        self.qkvg_proj = nn.Linear(
            dim, 2 * (n_heads + n_kv_heads) * head_dim, bias=False
        )
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.window = args.sliding_window if use_sliding else None
        self.use_rope = use_rope
        if use_rope:
            self.rope = nn.RoPE(head_dim, traditional=True, base=args.rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        return self.o_proj(self.attend(x, mask, cache))

    def attend(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        """The attention before o_proj."""
        B, L, _ = x.shape

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkvg = self.qkvg_proj(x)
        norm_args = {
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "eps": self.eps,
            "query_scale": self.query_scale,
        }
        if self.use_rope:
            # Also rotates q and k, at the positions after the cache.
            offset = cache.offset if cache is not None else 0
            queries, keys = qk_norm_rope(
                qkvg, **norm_args, rope_base=self.rope.base, offset=offset
            )
        else:
            queries, keys = qk_norm(qkvg, **norm_args)
        values = qkvg[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
        gate = qkvg[..., q_dim + 2 * kv_dim :]

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        if self.window is None:
            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
        else:
            output = windowed_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=self.scale,
                mask=mask,
                window=self.window,
            )

        return rms_norm_sigmoid_gate(output, gate, eps=self.eps)


class MoEGate(nn.Module):
    """The router, (num_experts, dim) for a gemv, and its score bias."""

    def __init__(self, dim: int, num_experts: int):
        super().__init__()
        self.weight = mx.zeros((num_experts, dim), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((num_experts,), dtype=mx.float32)


class PreciseSwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return precise_swiglu(x, gate, x)


def row_parallel_linear(
    linear: nn.Linear, x: mx.array, group: mx.distributed.Group
) -> mx.array:
    assert "bias" not in linear, "Linear layers with a bias are not supported."
    rows = linear.weight.shape[0] // group.size()
    r = group.rank()
    part = x @ linear.weight[r * rows : (r + 1) * rows].T
    return gather_last_axis(part, group)


class MoE(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()

        dim = args.hidden_size
        compressed = args.moe_hidden_size
        num_experts = args.num_local_experts

        self.top_k = args.num_experts_per_tok
        self.route_scale = args.routed_scaling_factor
        self.score_eps = _ROUTER_SCORE_EPS
        self.router_multiplier = args.output_multiplier

        self.gate = MoEGate(dim, num_experts)

        # The experts run at a compressed width, between the two projections.
        self.pre_expert_proj = nn.Linear(dim, compressed, bias=False)
        self.pre_expert_norm = nn.RMSNorm(compressed, eps=args.rms_norm_eps)
        self.experts = SwitchGLU(
            compressed,
            args.moe_intermediate_size,
            num_experts,
            activation=PreciseSwiGLU(),
        )
        # The checkpoint stores this norm under the experts.
        self.experts.post_expert_norm = InputScaleRMSNorm(
            compressed, eps=args.post_norm_eps
        )
        self.post_expert_proj = nn.Linear(compressed, dim, bias=False)

        self.sharding_group = None

    def __call__(self, x: mx.array) -> mx.array:
        group = self.sharding_group
        if group is not None:
            x = sum_gradients(group)(x)
        # Quantized expert projections stay whole.
        split = (
            group is not None
            and group.size() > 1
            and x.size // x.shape[-1] <= POOLED_TP_MAX_TOKENS
            and isinstance(self.pre_expert_proj, nn.Linear)
            and isinstance(self.post_expert_proj, nn.Linear)
        )

        logits = x.astype(mx.float32) @ self.gate.weight.T
        inds, weights = expert_routing(
            logits,
            self.gate.e_score_correction_bias,
            top_k=self.top_k,
            multiplier=self.router_multiplier,
            score_eps=self.score_eps,
            route_scale=self.route_scale,
        )

        h = (
            row_parallel_linear(self.pre_expert_proj, x, group)
            if split
            else self.pre_expert_proj(x)
        )
        h = self.experts(self.pre_expert_norm(h), inds)
        if group is not None:
            # Sum the expert outputs before the post-expert norm.
            h = mx.distributed.all_sum(h, group=group)
        norm = self.experts.post_expert_norm
        h = post_expert_norm_combine(h, weights, norm_weight=norm.weight, eps=norm.eps)
        return (
            row_parallel_linear(self.post_expert_proj, h, group)
            if split
            else self.post_expert_proj(h)
        )

    def split_rows(
        self, x: mx.array, group: mx.distributed.Group, rows: int
    ) -> mx.array:
        """__call__ for this rank's rows (see own_rows) of a chunk of `rows` rows."""
        # The fp32 router can give other results for fewer rows (other matmul kernel),
        # so it runs on `rows` rows. The zero rows are not used.
        pad = mx.zeros((rows - x.shape[0], x.shape[-1]), dtype=x.dtype)
        logits = mx.concatenate([x, pad]).astype(mx.float32) @ self.gate.weight.T
        inds, weights = expert_routing(
            logits[: x.shape[0]],
            self.gate.e_score_correction_bias,
            top_k=self.top_k,
            multiplier=self.router_multiplier,
            score_eps=self.score_eps,
            route_scale=self.route_scale,
        )
        h = gather_rows(self.pre_expert_norm(self.pre_expert_proj(x)), group, rows)
        h = sum_own_rows(self.experts(h, gather_rows(inds, group, rows)), group)
        norm = self.experts.post_expert_norm
        h = post_expert_norm_combine(h, weights, norm_weight=norm.weight, eps=norm.eps)
        return self.post_expert_proj(h)


def residual_gate_coefficients(
    gate: mx.array, *, temperature: float = 0.3, eps: float = 1e-3
) -> tuple[mx.array, mx.array]:
    """Return the weights of the stream and of the branch for a gate."""
    w = gate.astype(mx.float32) / temperature
    beta = mx.sigmoid(w)
    alpha = mx.sqrt(mx.clip(mx.sigmoid(-w) * (1.0 + beta), eps, None))
    return alpha, beta


class TransformerBlock(nn.Module):
    def __init__(self, args: TextArgs, *, use_rope: bool, use_sliding: bool):
        super().__init__()

        dim = args.hidden_size
        self.use_sliding = use_sliding
        self.post_norm_eps = args.post_norm_eps

        self.input_layernorm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
        self.self_attn = Attention(args, use_rope=use_rope, use_sliding=use_sliding)
        self.pre_feedforward_layernorm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
        self.mlp = MoE(args)
        self.post_feedforward_layernorm = InputScaleRMSNorm(dim, eps=args.post_norm_eps)
        # Sanitize computes these from the fixed gates. The defaults are the
        # values for a zero gate.
        zero_gate = mx.zeros((dim,))
        self.add_attn_alpha, self.add_attn_beta = residual_gate_coefficients(zero_gate)
        self.add_ffn_alpha, self.add_ffn_beta = residual_gate_coefficients(zero_gate)

    def __call__(
        self,
        x: mx.array,
        *,
        mask: mx.array | None = None,
        cache: Any | None = None,
        attn_input: mx.array | None = None,
        next_norm: nn.Module | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        if attn_input is None:
            attn_input = self.input_layernorm(x).astype(mx.bfloat16)
        h, ffn_input = self._add_attn(self.self_attn(attn_input, mask, cache), x)
        return self._add_ffn(self.mlp(ffn_input), h, next_norm)

    def _add_attn(self, r: mx.array, x: mx.array) -> tuple[mx.array, mx.array]:
        """The stream after the attention output r, and the MoE input."""
        return norm_add_norm(
            r,
            x,
            alpha=self.add_attn_alpha,
            beta=self.add_attn_beta,
            post_weight=None,
            post_eps=self.post_norm_eps,
            next_norm=self.pre_feedforward_layernorm,
        )

    def _add_ffn(
        self, r: mx.array, h: mx.array, next_norm: nn.Module | None
    ) -> tuple[mx.array, mx.array | None]:
        """The stream after the MoE output r, and the next block's input."""
        return norm_add_norm(
            r,
            h,
            alpha=self.add_ffn_alpha,
            beta=self.add_ffn_beta,
            post_weight=self.post_feedforward_layernorm.weight,
            post_eps=self.post_feedforward_layernorm.eps,
            next_norm=next_norm,
        )

    def split_rows(
        self,
        x: mx.array,
        *,
        mask: mx.array | str | None,
        cache: Any,
        attn_input: mx.array,
        next_norm: nn.Module | None,
        rows: int,
    ) -> tuple[mx.array, mx.array | None]:
        """__call__ where x has this rank's rows of the stream (see own_rows)
        and attn_input all `rows` rows."""
        group = self.mlp.sharding_group
        # This rank's part of o_proj, summed for this rank's rows only.
        r = self.self_attn.attend(attn_input, mask, cache)
        r = partial_product(self.self_attn.o_proj, r)
        r = sum_own_rows(r.reshape(rows, -1), group)
        h, ffn_input = self._add_attn(r, x)
        r = self.mlp.split_rows(ffn_input, group, rows)
        h, next_input = self._add_ffn(r, h, next_norm)
        if next_input is not None:
            next_input = gather_rows(next_input, group, rows)
            next_input = next_input.reshape(attn_input.shape)
        return h, next_input


class WeightlessRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class PreciseLayerNorm(nn.LayerNorm):
    """As PyTorch: LayerNorm in fp32, rounded once."""

    def __call__(self, x: mx.array) -> mx.array:
        f = mx.float32
        w, b = self.weight.astype(f), self.bias.astype(f)
        return mx.fast.layer_norm(x.astype(f), w, b, self.eps).astype(x.dtype)
